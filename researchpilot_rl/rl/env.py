import copy

from researchpilot_rl.agent.answer import answer_from_evidence
from researchpilot_rl.retrieval.hybrid import titles_in_question
from researchpilot_rl.rl.reward import RewardConfig, reward_components, terminal_metrics
from researchpilot_rl.rl.state import ACTIONS, State
from researchpilot_rl.tools.registry import Registry


class ToolEnv:
    """D38：一次动作真的改变可见证据/历史/预算，而不是一次性给答案打分。

    agent 看不到 _example 中的标准答案；它仅在 episode 结束时用于训练奖励。
    Search 只返回候选信息，ReadChunk 才把原文加入 evidence，Finish 才回答。
    """

    def __init__(self, index, budget=8, reward=None, timeout=2.0, include_history=True):
        if not 1 <= budget <= 8:
            raise ValueError("Tool budget must be 1..8")
        self.index, self.budget, self.reward_config = (
            index,
            budget,
            reward or RewardConfig(),
        )
        self.timeout, self.include_history = timeout, include_history
        self.state = None

    def reset(self, example):
        self._example = copy.deepcopy(example)  # gold used only in terminal reward
        self.state = State(
            question=example["question"], query=example["question"], budget=self.budget
        )
        self.answer = None
        self.registry = Registry(self.timeout)
        self.registry.register("Search", lambda query: self.index.search(query, 5))
        self.registry.register(
            "ReadChunk", lambda chunk_id: copy.deepcopy(self.index.by_id[chunk_id])
        )
        self.registry.register(
            "RewriteQuery", lambda query: " ".join(titles_in_question(query)) or query
        )
        self.registry.register(
            "Rerank",
            lambda: self.index.rerank(self.state.question, self.state.candidates),
        )
        self.registry.register("Finish", lambda: {})
        return self.state.features(self.include_history), {
            "mask": self.state.action_mask()
        }

    def arguments_for(self, name):
        if name == "Search":
            return {"query": self.state.query}
        if name == "RewriteQuery":
            return {"query": self.state.question}
        if name == "ReadChunk":
            read = {doc["id"] for doc in self.state.evidence}
            candidate = next(
                (row for row in self.state.candidates if row["id"] not in read), None
            )
            return {"chunk_id": candidate["id"] if candidate else "missing"}
        return {}

    def step(self, action, arguments=None):
        if self.state is None or self.state.done:
            raise RuntimeError("reset required before stepping a finished environment")
        name = (
            ACTIONS[action]
            if isinstance(action, int) and 0 <= action < len(ACTIONS)
            else str(action)
        )
        arguments = self.arguments_for(name) if arguments is None else arguments
        result = self.registry.execute(
            name, arguments, budget=self.budget - self.state.calls
        )
        # 无效调用也收费；超时重试若启用，也必须逐次占用同一个预算。
        self.state.calls += result.attempts
        if result.ok:
            if name in ("Search", "Rerank"):
                self.state.candidates = result.observation
                self.state.searched = True
                self.state.reranked = name == "Rerank"
            elif name == "ReadChunk":
                if result.observation["id"] not in {
                    doc["id"] for doc in self.state.evidence
                }:
                    self.state.evidence.append(result.observation)
            elif name == "RewriteQuery":
                self.state.query = result.observation
                self.state.rewritten = True
        terminated = result.ok and name == "Finish"
        truncated = self.state.calls >= self.budget and not terminated
        self.state.done = bool(terminated or truncated)
        metrics = {}
        if self.state.done:
            self.answer = answer_from_evidence(self.state.question, self.state.evidence)
            if "answer" in self._example:
                metrics = terminal_metrics(self.answer, self._example)
        components = reward_components(
            self.reward_config, result.attempts, not result.ok, self.state.done, metrics
        )
        reward = sum(components.values())
        event = dict(
            name=name,
            arguments=arguments,
            ok=result.ok,
            error=result.error,
            observation=result.observation,
            attempts=result.attempts,
            calls=self.state.calls,
            reward=reward,
            reward_components=components,
            seconds=result.seconds,
            terminated=bool(terminated),
            truncated=bool(truncated),
        )
        self.state.history.append(event)
        return (
            self.state.features(self.include_history),
            reward,
            bool(terminated),
            bool(truncated),
            dict(mask=self.state.action_mask(), metrics=metrics, event=event),
        )
