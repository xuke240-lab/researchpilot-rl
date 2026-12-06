import argparse

from researchpilot_rl.io import DATA, read_jsonl
from researchpilot_rl.retrieval.hybrid import HybridIndex


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default=str(DATA / "corpus.jsonl"))
    parser.add_argument("--output", default="data/index")
    parser.add_argument("--dense", action="store_true")
    parser.add_argument("--model", default="data/models/minilm")
    args = parser.parse_args()
    documents = read_jsonl(args.corpus)
    dense = None
    if args.dense:
        from researchpilot_rl.retrieval.dense import DenseIndex

        dense = DenseIndex(documents, args.model)
    HybridIndex(documents, dense).save(args.output)
    print(f"Saved {len(documents)} documents; dense={dense is not None}; {args.output}")
