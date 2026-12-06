import collections
import math
import re


def tokenize(text):
    return re.findall(r"\w+", text.casefold())


class BM25:
    def __init__(self, documents, k1=1.5, b=0.75):
        self.documents, self.k1, self.b = documents, k1, b
        self.lengths = []
        self.postings = collections.defaultdict(list)
        for index, document in enumerate(documents):
            words = tokenize(document["text"])
            self.lengths.append(len(words))
            for word, frequency in collections.Counter(words).items():
                self.postings[word].append((index, frequency))
        self.average_length = sum(self.lengths) / max(1, len(self.lengths))

    def search(self, query, k=5):
        scores = collections.defaultdict(float)
        n = len(self.documents)
        for word in set(tokenize(query)):
            postings = self.postings.get(word, [])
            idf = math.log(1 + (n - len(postings) + 0.5) / (len(postings) + 0.5))
            for index, frequency in postings:
                denominator = frequency + self.k1 * (
                    1 - self.b + self.b * self.lengths[index] / self.average_length
                )
                scores[index] += idf * frequency * (self.k1 + 1) / denominator
        return [
            dict(
                id=self.documents[index]["id"],
                title=self.documents[index]["title"],
                score=score,
            )
            for index, score in sorted(
                scores.items(), key=lambda item: (-item[1], item[0])
            )[:k]
        ]
