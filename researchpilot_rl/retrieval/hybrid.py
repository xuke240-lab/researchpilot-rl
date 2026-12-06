import collections
import functools
import re
from pathlib import Path

from researchpilot_rl.io import DATA, read_jsonl, sha256, write_json, write_jsonl
from researchpilot_rl.retrieval.bm25 import BM25, tokenize


def titles_in_question(question):
    return re.findall(r'"([^"\n]+)"', question)


def title_similarity(query, title):
    a, b = set(tokenize(query)), set(tokenize(title))
    return len(a & b) / max(1, len(a | b))


class HybridIndex:
    def __init__(self, documents, dense=None):
        if len({doc["id"] for doc in documents}) != len(documents):
            raise ValueError("Duplicate document IDs")
        self.documents, self.dense = documents, dense
        self.by_id = {doc["id"]: doc for doc in documents}
        self.bm25 = BM25(documents)

    @functools.lru_cache(maxsize=4096)
    def _search(self, query, k):
        sparse = self.bm25.search(query, max(k, 10))
        if self.dense is None:
            return tuple((row["id"], row["title"], row["score"]) for row in sparse[:k])
        ranks = collections.defaultdict(float)
        for rows in (sparse, self.dense.search(query, max(k, 10))):
            for rank, row in enumerate(rows, 1):
                ranks[row["id"]] += 1 / (60 + rank)
        return tuple(
            (key, self.by_id[key]["title"], score)
            for key, score in sorted(
                ranks.items(), key=lambda item: (-item[1], item[0])
            )[:k]
        )

    def search(self, query, k=5):
        return [
            dict(id=key, title=title, score=score)
            for key, title, score in self._search(query, k)
        ]

    def rerank(self, query, candidates):
        titles = titles_in_question(query) or [query]
        return sorted(
            candidates,
            key=lambda row: (
                -max(title_similarity(title, row["title"]) for title in titles),
                row["id"],
            ),
        )

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        write_jsonl(directory / "corpus.jsonl", self.documents)
        if self.dense:
            self.dense.save(directory)
        write_json(
            directory / "manifest.json",
            dict(
                schema=1,
                corpus_sha256=sha256(directory / "corpus.jsonl"),
                count=len(self.documents),
                dense=self.dense is not None,
                method="BM25 + MiniLM FAISS RRF" if self.dense else "BM25",
            ),
        )

    @classmethod
    def load(cls, directory, model_path="data/models/minilm"):
        import json

        directory = Path(directory)
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if sha256(directory / "corpus.jsonl") != manifest["corpus_sha256"]:
            raise ValueError("Index corpus checksum mismatch")
        documents = read_jsonl(directory / "corpus.jsonl")
        dense = None
        if manifest["dense"]:
            from researchpilot_rl.retrieval.dense import DenseIndex

            dense = DenseIndex(documents, model_path, directory)
        return cls(documents, dense)


def default_index():
    # Offline CPU default; explicit persisted index enables sentence embeddings.
    return HybridIndex(read_jsonl(DATA / "corpus.jsonl"))
