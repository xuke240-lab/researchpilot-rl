"""Download public model weights locally; never upload or use paid inference."""

import argparse
import json
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download


def fetch(model, destination):
    info = HfApi().model_info(model)
    snapshot_download(
        model,
        revision=info.sha,
        local_dir=destination,
        allow_patterns=[
            "*.json",
            "*.safetensors",
            "*.txt",
            "*.model",
            "*/config.json",
            "README.md",
            "LICENSE*",
        ],
    )
    result = dict(model=model, revision=info.sha, local_dir=destination)
    Path(destination, "download_manifest.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--output", default="data/models/qwen")
    args = parser.parse_args()
    fetch(args.model, args.output)
