from pathlib import Path

import numpy as np


class DenseIndex:
    """Normalized pretrained sentence embeddings with FAISS inner-product search.

    Model must already exist locally. There is no implicit remote request at serve time.
    """

    def __init__(self, documents, model_path="data/models/minilm", directory=None):
        import faiss
        from sentence_transformers import SentenceTransformer

        self.documents = documents
        self.model = SentenceTransformer(
            str(model_path), device="cpu", local_files_only=True
        )
        if directory and Path(directory, "dense.faiss").exists():
            self.index = faiss.read_index(str(Path(directory, "dense.faiss")))
        else:
            vectors = self.encode([doc["text"] for doc in documents])
            self.index = faiss.IndexFlatIP(vectors.shape[1])
            self.index.add(vectors)
        if self.index.ntotal != len(documents):
            raise ValueError("Dense index/document count mismatch")

    def encode(self, texts):
        return np.asarray(
            self.model.encode(
                texts, normalize_embeddings=True, show_progress_bar=False
            ),
            dtype="float32",
        )

    def search(self, query, k=5):
        scores, indices = self.index.search(
            self.encode([query]), min(k, len(self.documents))
        )
        return [
            dict(
                id=self.documents[i]["id"],
                title=self.documents[i]["title"],
                score=float(score),
            )
            for i, score in zip(indices[0], scores[0])
            if i >= 0
        ]

    def save(self, directory):
        import faiss

        Path(directory).mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(Path(directory, "dense.faiss")))
