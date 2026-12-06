import argparse
import csv
import time
from pathlib import Path

import numpy as np

from researchpilot_rl.io import DATA, read_jsonl, sha256, write_json, write_jsonl
from researchpilot_rl.retrieval.hybrid import HybridIndex, default_index
from researchpilot_rl.rl.baselines import Baseline, run_episode
from researchpilot_rl.rl.env import ToolEnv
from researchpilot_rl.rl.networks import LearnedPolicy
from researchpilot_rl.rl.reward import terminal_metrics


def token_f1(prediction, expected):
    import collections
    from researchpilot_rl.rl.reward import normalize

    a, b = normalize(prediction).split(), normalize(expected).split()
    overlap = sum((collections.Counter(a) & collections.Counter(b)).values())
    if not a or not b:
        return float(a == b)
    precision, recall = overlap / len(a), overlap / len(b)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def evaluate(index, examples, policy, budget=8):
    rows, traces = [], []
    env = ToolEnv(index, budget)
    for example in examples:
        t0 = time.perf_counter()
        answer, state = run_episode(env, example, policy)
        seconds = time.perf_counter() - t0
        metrics = terminal_metrics(answer, example)
        retrieved = {row["id"] for row in index.search(example["question"], 5)}
        gold = set(example["evidence_ids"])
        recall = len(retrieved & gold) / len(gold) if gold else None
        row = dict(
            id=example["id"],
            difficulty=example["difficulty"],
            answer=answer.answer,
            expected=example["answer"],
            f1=token_f1(answer.answer, example["answer"]),
            calls=state.calls,
            latency_seconds=seconds,
            recall_at_5=recall,
            budget_violation=int(state.calls > budget),
            tool_errors=sum(not event["ok"] for event in state.history),
            **metrics,
        )
        rows.append(row)
        traces.append(
            dict(
                id=example["id"],
                question=example["question"],
                expected=example["answer"],
                result=answer.model_dump(),
                events=state.history,
                metrics=row,
            )
        )
    keys = [
        "correct",
        "f1",
        "calls",
        "citation_precision",
        "evidence_recall",
        "budget_violation",
        "tool_errors",
    ]
    summary = {key: float(np.mean([row[key] for row in rows])) for key in keys}
    summary.update(
        count=len(rows),
        success_at_budget=summary["correct"],
        budget=budget,
        p90_latency_seconds=float(
            np.percentile([row["latency_seconds"] for row in rows], 90)
        ),
        recall_at_5=float(
            np.mean(
                [row["recall_at_5"] for row in rows if row["recall_at_5"] is not None]
            )
        ),
    )
    return summary, rows, traces


def run(
    output="reports/eval", checkpoint=None, split="test", index_path=None, budget=8
):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    examples = [row for row in read_jsonl(DATA / "qa.jsonl") if row["split"] == split]
    index = HybridIndex.load(index_path) if index_path else default_index()
    policies = [(name, Baseline(name)) for name in ["random", "fixed", "heuristic"]]
    if checkpoint:
        policies.append(("ppo", LearnedPolicy.load(checkpoint)))
    summaries = []
    for name, policy in policies:
        summary, rows, traces = evaluate(index, examples, policy, budget)
        summary.update(policy=name, split=split, qa_sha256=sha256(DATA / "qa.jsonl"))
        summaries.append(summary)
        write_json(output / f"{name}_summary.json", summary)
        write_jsonl(output / f"{name}_predictions.jsonl", rows)
        write_jsonl(output / f"{name}_traces.jsonl", traces)
        print(summary, flush=True)
    with (output / "policy_compare.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=summaries[0].keys())
        writer.writeheader()
        writer.writerows(summaries)
    return summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="reports/eval")
    parser.add_argument("--checkpoint")
    parser.add_argument(
        "--split", choices=["train", "validation", "test"], default="test"
    )
    parser.add_argument("--index")
    parser.add_argument("--budget", type=int, default=8)
    args = parser.parse_args()
    run(args.output, args.checkpoint, args.split, args.index, args.budget)
