import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

import torch

from mini_llm.tokenizer import ByteBPE

SOURCE = "https://www.gutenberg.org/ebooks/100.txt.utf-8"


def prepare(output="data/pretrain", input_path=None, max_chars=1200000):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if input_path:
        raw = Path(input_path).read_bytes()
        source = str(input_path)
    else:
        source = SOURCE
        request = urllib.request.Request(
            source, headers={"User-Agent": "ResearchPilot-RL/0.1 (educational corpus)"}
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            raw = response.read()
    text = raw.decode("utf-8-sig")
    # Exclude Gutenberg headers/license from training; source file retained locally.
    start_marker = text.find("*** START OF THE PROJECT GUTENBERG EBOOK")
    if start_marker >= 0:
        text = text[text.find("\n", start_marker) + 1 :]
    end_marker = text.find("*** END OF THE PROJECT GUTENBERG EBOOK")
    if end_marker >= 0:
        text = text[:end_marker]
    text = text[:max_chars]
    if len(text) < 10000:
        raise ValueError("Corpus must contain at least 10,000 characters")
    # Contiguous splits, 1024 character guard gaps, tokenizer fit on training only.
    a, b = int(len(text) * 0.8), int(len(text) * 0.9)
    splits = {
        "train": text[:a],
        "validation": text[a + 1024 : b],
        "test": text[b + 1024 :],
    }
    tokenizer = ByteBPE.train([splits["train"][:100000]], 384)
    tokenizer.save(output / "tokenizer.json")
    counts = {}
    for name, split in splits.items():
        ids = tokenizer.encode(split, add_eos=True)
        torch.save(torch.tensor(ids, dtype=torch.long), output / f"{name}.pt")
        counts[name] = len(ids)
    (output / "source.txt").write_bytes(raw)
    manifest = dict(
        source=source,
        sha256=hashlib.sha256(raw).hexdigest(),
        max_chars=max_chars,
        license="Shakespeare text: public domain; Gutenberg metadata https://www.gutenberg.org/ebooks/100",
        split="contiguous 80/10/10 with 1024-character gaps; tokenizer uses training prefix only",
        vocab_size=tokenizer.vocab_size,
        token_counts=counts,
    )
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/pretrain")
    parser.add_argument("--input")
    args = parser.parse_args()
    print(prepare(args.output, args.input))
