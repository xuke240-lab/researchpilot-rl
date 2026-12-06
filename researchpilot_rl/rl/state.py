from dataclasses import asdict, dataclass, field

import numpy as np

from researchpilot_rl.agent.answer import coverage
from researchpilot_rl.retrieval.hybrid import title_similarity, titles_in_question

ACTIONS = ("Search", "ReadChunk", "RewriteQuery", "Rerank", "Finish")
OBS_DIM = 16


@dataclass
class State:
    question: str
    query: str
    budget: int = 8
    calls: int = 0
    candidates: list = field(default_factory=list)
    evidence: list = field(default_factory=list)
    history: list = field(default_factory=list)
    searched: bool = False
    rewritten: bool = False
    reranked: bool = False
    done: bool = False

    def serialize(self):
        return asdict(self)

    @classmethod
    def deserialize(cls, payload):
        return cls(**payload)

    def features(self, include_history=True):
        titles = titles_in_question(self.question)
        similarities = [
            max((title_similarity(title, row["title"]) for title in titles), default=0)
            for row in self.candidates
        ]
        read_ids = {row["id"] for row in self.evidence}
        unread = sum(row["id"] not in read_ids for row in self.candidates)
        history = [0.0] * 5
        if include_history == "last3_counts" and self.history:
            # 固定维度的最近3步动作频率，保留多步信息但不保留这3步内的顺序。
            recent = self.history[-3:]
            for event in recent:
                if event["name"] in ACTIONS:
                    history[ACTIONS.index(event["name"])] += 1.0 / len(recent)
        elif include_history and self.history:
            name = self.history[-1]["name"]
            if name in ACTIONS:
                history[ACTIONS.index(name)] = 1.0
        # Only question/retrieval/read/history features. No gold answer, ID or reward.
        return np.asarray(
            [
                (self.budget - self.calls) / self.budget,
                self.calls / self.budget,
                min(len(self.question), 2000) / 2000,
                min(len(titles), 2) / 2,
                min(len(self.candidates), 5) / 5,
                min(len(self.evidence), 5) / 5,
                coverage(self.question, self.evidence),
                max(similarities, default=0),
                min(unread, 5) / 5,
                float(self.searched),
                float(self.rewritten),
            ]
            + history,
            dtype=np.float32,
        )

    def action_mask(self):
        read_ids = {row["id"] for row in self.evidence}
        return np.asarray(
            [
                not self.done,
                not self.done
                and any(row["id"] not in read_ids for row in self.candidates),
                not self.done and not self.rewritten,
                not self.done and bool(self.candidates) and not self.reranked,
                not self.done,
            ],
            dtype=bool,
        )
