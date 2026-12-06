import random

from researchpilot_rl.agent.answer import coverage
from researchpilot_rl.retrieval.hybrid import title_similarity, titles_in_question


def heuristic(state):
    if not state.searched:
        return 0
    if coverage(state.question, state.evidence) == 1:
        return 4
    titles = titles_in_question(state.question)
    read = {doc["id"] for doc in state.evidence}
    useful = any(
        row["id"] not in read
        and any(title_similarity(title, row["title"]) >= 0.9 for title in titles)
        for row in state.candidates
    )
    if useful:
        return 1
    if not state.rewritten:
        return 2
    if state.history and state.history[-1]["name"] == "RewriteQuery":
        return 0
    return 4


class Baseline:
    def __init__(self, kind="heuristic", seed=42):
        if kind not in ("heuristic", "random", "fixed"):
            raise ValueError(kind)
        self.kind, self.rng = kind, random.Random(seed)

    def __call__(self, state):
        if self.kind == "heuristic":
            return heuristic(state)
        if self.kind == "fixed":
            return [0, 1, 1, 4][min(len(state.history), 3)]
        legal = [i for i, valid in enumerate(state.action_mask()) if valid]
        return self.rng.choice(legal)


def run_episode(env, example, policy):
    env.reset(example)
    while not env.state.done:
        env.step(int(policy(env.state)))
    return env.answer, env.state
