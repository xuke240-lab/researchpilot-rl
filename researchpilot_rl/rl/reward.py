import re
from dataclasses import dataclass

from researchpilot_rl.agent.answer import ABSTAIN


def normalize(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


@dataclass
class RewardConfig:
    correctness: float = 1.0
    grounding: float = 0.3
    tool_cost: float = 0.03
    invalid: float = 0.15


def terminal_metrics(answer, example):
    correct = float(normalize(answer.answer) == normalize(example["answer"]))
    predicted = {citation.chunk_id for citation in answer.citations}
    expected = set(example["evidence_ids"])
    precision = (
        len(predicted & expected) / len(predicted)
        if predicted
        else float(not expected and answer.answer == ABSTAIN)
    )
    recall = (
        len(predicted & expected) / len(expected) if expected else float(not predicted)
    )
    return dict(
        correct=correct,
        citation_precision=precision,
        evidence_recall=recall,
        grounded=float(predicted == expected and bool(correct)),
    )


def reward_components(config, attempts, invalid=False, terminal=False, metrics=None):
    metrics = metrics or {}
    return dict(
        correctness=config.correctness * metrics.get("correct", 0) if terminal else 0.0,
        grounding=config.grounding * metrics.get("grounded", 0) if terminal else 0.0,
        tool_cost=-config.tool_cost * attempts,
        invalid=-config.invalid * int(invalid),
    )
