"""Deterministic byte BPE with lossless UTF-8 round trips and explicit specials."""

import collections
import json
from pathlib import Path


class ByteBPE:
    PAD, BOS, EOS = 256, 257, 258

    def __init__(self, merges=None):
        self.merges = [tuple(pair) for pair in (merges or [])]
        self.vocab = {i: bytes([i]) for i in range(256)}
        for index, (a, b) in enumerate(self.merges, 259):
            self.vocab[index] = self.vocab[a] + self.vocab[b]

    @property
    def vocab_size(self):
        return 259 + len(self.merges)

    @staticmethod
    def _merge(tokens, pair, index):
        result, i = [], 0
        while i < len(tokens):
            if i + 1 < len(tokens) and (tokens[i], tokens[i + 1]) == pair:
                result.append(index)
                i += 2
            else:
                result.append(tokens[i])
                i += 1
        return result

    @classmethod
    def train(cls, texts, vocab_size=384):
        if vocab_size < 259:
            raise ValueError("vocab_size must include 256 bytes and 3 specials")
        sequences = [list(text.encode("utf-8")) for text in texts]
        merges = []
        while len(merges) + 259 < vocab_size:
            counts = collections.Counter(
                pair for tokens in sequences for pair in zip(tokens, tokens[1:])
            )
            if not counts:
                break
            pair = min(counts, key=lambda pair: (-counts[pair], pair))
            if counts[pair] < 2:
                break
            index = len(merges) + 259
            sequences = [cls._merge(tokens, pair, index) for tokens in sequences]
            merges.append(pair)
        return cls(merges)

    def encode(self, text, add_bos=False, add_eos=False):
        tokens = list(text.encode("utf-8"))
        for index, pair in enumerate(self.merges, 259):
            tokens = self._merge(tokens, pair, index)
        return (
            ([self.BOS] if add_bos else []) + tokens + ([self.EOS] if add_eos else [])
        )

    def decode(self, tokens):
        payload = b"".join(
            self.vocab[token]
            for token in tokens
            if token not in (self.PAD, self.BOS, self.EOS)
        )
        return payload.decode("utf-8", errors="replace")

    def save(self, path):
        Path(path).write_text(json.dumps({"merges": self.merges}), encoding="utf-8")

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8"))["merges"])
