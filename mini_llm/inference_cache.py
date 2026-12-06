import argparse
import json
import time
from pathlib import Path

import torch

from mini_llm.generate import generate, load_model
from mini_llm.tokenizer import ByteBPE


def benchmark(checkpoint, tokenizer_path="data/pretrain/tokenizer.json"):
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(checkpoint, device)
    tokenizer = ByteBPE.load(tokenizer_path)
    rows = []
    for prompt in ["The king", "What is love?", "ROMEO:", "To be", "First Citizen:"]:
        ids = torch.tensor([tokenizer.encode(prompt)], device=device)
        outputs = []
        for cached in [False, True]:
            generate(model, ids, 4, temperature=0, use_cache=cached, eos_id=-1)
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            output = generate(
                model, ids, 48, temperature=0, use_cache=cached, eos_id=-1
            )
            if device == "cuda":
                torch.cuda.synchronize()
            seconds = time.perf_counter() - t0
            outputs.append(output)
            rows.append(
                dict(
                    prompt=prompt,
                    cache=cached,
                    seconds=seconds,
                    tokens_per_second=48 / seconds,
                    sample=tokenizer.decode(output[0].tolist()),
                )
            )
        rows[-1]["greedy_equal"] = torch.equal(*outputs)
    return dict(
        device=device,
        results=rows,
        all_equal=all(row.get("greedy_equal", True) for row in rows),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="experiments/pretrain_run01/last.pt")
    args = parser.parse_args()
    result = benchmark(args.checkpoint)
    Path("reports").mkdir(exist_ok=True)
    Path("reports/cache_benchmark.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, indent=2))
