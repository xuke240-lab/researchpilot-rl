import os
import time

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator

from researchpilot_rl.io import DATA, read_jsonl
from researchpilot_rl.observability.traces import TraceStore, redact
from researchpilot_rl.retrieval.hybrid import HybridIndex, default_index
from researchpilot_rl.rl.baselines import Baseline, run_episode
from researchpilot_rl.rl.env import ToolEnv
from researchpilot_rl.rl.networks import LearnedPolicy


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    question: str = Field(min_length=1, max_length=2000)
    budget: int = Field(default=8, ge=1, le=8)
    policy: str = Field(default="heuristic", pattern="^(heuristic|random|fixed|ppo)$")

    @field_validator("question")
    @classmethod
    def nonempty(cls, value):
        if not value.strip():
            raise ValueError("Question must contain text")
        return value.strip()


def create_app(index=None, learned_policy=None, store=None, timeout=2.0):
    index = index if index is not None else default_index()
    store = store if store is not None else TraceStore()
    app = FastAPI(title="ResearchPilot-RL", version="0.1.0")
    app.state.index, app.state.store = index, store

    @app.get("/health")
    def health():
        return dict(
            status="ok",
            documents=len(index.documents),
            dense=index.dense is not None,
            ppo_loaded=learned_policy is not None,
            answerer="metadata_extractive_v1",
        )

    @app.post("/ask")
    def ask(request: AskRequest):
        if request.policy == "ppo" and learned_policy is None:
            raise HTTPException(
                503, "PPO checkpoint not loaded; set RP_POLICY_CHECKPOINT"
            )
        policy = learned_policy if request.policy == "ppo" else Baseline(request.policy)
        env, t0 = ToolEnv(index, request.budget, timeout=timeout), time.perf_counter()
        answer, state = run_episode(env, {"question": request.question}, policy)
        record = dict(
            question=request.question,
            result=answer.model_dump(),
            trace=state.history,
            calls=state.calls,
            budget=request.budget,
            policy=request.policy,
            latency_seconds=time.perf_counter() - t0,
            token_usage=None,
            token_usage_note="Default answerer is extractive and makes no LLM API/token calls",
        )
        request_id = store.put(record)
        return redact(dict(request_id=request_id, **record))

    @app.get("/trace/{request_id}")
    def trace(request_id: str):
        record = store.get(request_id)
        if record is None:
            raise HTTPException(404, "Trace not found or expired")
        return record

    @app.get("/trace")
    def trace_query(request_id: str):
        return trace(request_id)

    @app.post("/eval")
    def evaluate():
        # Fixed local benchmark; callers cannot inject paths, shell commands or gold.
        from researchpilot_rl.eval.run_eval import evaluate as evaluate_policy

        examples = [
            row for row in read_jsonl(DATA / "qa.jsonl") if row["split"] == "test"
        ]
        summary, _, _ = evaluate_policy(
            index, examples, learned_policy or Baseline("heuristic")
        )
        return summary

    return app


def configured_app():
    index_path = os.environ.get("RP_INDEX")
    checkpoint = os.environ.get("RP_POLICY_CHECKPOINT")
    index = HybridIndex.load(index_path) if index_path else default_index()
    policy = LearnedPolicy.load(checkpoint) if checkpoint else None
    return create_app(index, policy, TraceStore(directory="data/traces"))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(configured_app(), host="127.0.0.1", port=8000)
