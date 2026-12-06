import argparse
import csv
import hashlib
import json
import math
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import yaml

from mini_llm.model import MiniLM, ModelConfig
from src.train.checkpoint import load_checkpoint, save_checkpoint, seed_everything


def sample_batch(tokens, batch_size, context, generator, device):
    """D15/16：取 T+1 个连续 token，输入前 T 个，目标后 T 个。"""
    if len(tokens) <= context:
        raise ValueError("Split shorter than context")
    offsets = torch.randint(len(tokens) - context, (batch_size,), generator=generator)
    block = torch.stack([tokens[i : i + context + 1] for i in offsets.tolist()]).to(
        device
    )
    return block[:, :-1], block[:, 1:]


@torch.no_grad()
def evaluate(model, tokens, config, device):
    model.eval()
    generator = torch.Generator().manual_seed(1729)
    losses = []
    for _ in range(config["eval_batches"]):
        x, y = sample_batch(
            tokens, config["batch_size"], model.config.context, generator, device
        )
        losses.append(model(x, y)["loss"].item())
    model.train()
    return sum(losses) / len(losses)


def train(
    config,
    data_dir="data/pretrain",
    output="experiments/pretrain_run01",
    resume=None,
    device=None,
):
    seed_everything(config["seed"])
    torch.set_num_threads(4)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    output, data_dir = Path(output), Path(data_dir)
    output.mkdir(parents=True, exist_ok=True)
    model = MiniLM(ModelConfig(**config["model"])).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        betas=(0.9, 0.95),
        weight_decay=0.1,
    )
    train_tokens = torch.load(data_dir / "train.pt", weights_only=True)
    validation_tokens = torch.load(data_dir / "validation.pt", weights_only=True)
    generator = torch.Generator().manual_seed(config["seed"])
    start, rows = 0, []
    if resume:
        saved = load_checkpoint(resume, model, optimizer)
        if saved["config"] != config:
            raise ValueError("Resume configuration mismatch")
        start, rows = saved["epoch"], saved["extra"]["history"]
        generator.set_state(saved["extra"]["sampler_state"])
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    initial_validation = evaluate(model, validation_tokens, config, device)
    t0 = time.perf_counter()
    for step in range(start, config["steps"]):
        warmup = config["warmup_steps"]
        multiplier = (
            (step + 1) / max(1, warmup)
            if step < warmup
            else 0.1
            + 0.9
            * 0.5
            * (
                1
                + math.cos(math.pi * (step - warmup) / max(1, config["steps"] - warmup))
            )
        )
        for group in optimizer.param_groups:
            group["lr"] = config["learning_rate"] * multiplier
        x, y = sample_batch(
            train_tokens, config["batch_size"], model.config.context, generator, device
        )
        optimizer.zero_grad(set_to_none=True)
        context = (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if device == "cuda"
            else nullcontext()
        )
        # CUDA 上用 bf16 做矩阵计算；softmax/loss 等关键计算仍由实现处理精度。
        with context:
            loss = model(x, y)["loss"]
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite LM loss at {step}")
        loss.backward()
        # 先 backward，再裁剪，再 step；裁剪改变梯度，不直接限制参数值。
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if (
            step == start
            or (step + 1) % config["eval_every"] == 0
            or step + 1 == config["steps"]
        ):
            row = dict(
                step=step + 1,
                train_loss=loss.item(),
                val_loss=evaluate(model, validation_tokens, config, device),
                lr=optimizer.param_groups[0]["lr"],
                grad_norm=float(norm),
            )
            rows.append(row)
            print(json.dumps(row), flush=True)
            save_checkpoint(
                output / "last.pt",
                model,
                optimizer,
                step + 1,
                config,
                history=rows,
                sampler_state=generator.get_state(),
            )
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    manifest_bytes = (data_dir / "manifest.json").read_bytes()
    result = dict(
        config=config,
        device=device,
        parameter_count=sum(p.numel() for p in model.parameters()),
        initial_val_loss=initial_validation,
        final_val_loss=rows[-1]["val_loss"],
        seconds=elapsed,
        tokens_per_second=(config["steps"] - start)
        * config["batch_size"]
        * model.config.context
        / elapsed,
        peak_cuda_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else 0,
        corpus_manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
        note="Short educational run; loss decrease is not a general language capability claim.",
    )
    (output / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/mini_llm.yaml")
    parser.add_argument("--data", default="data/pretrain")
    parser.add_argument("--output", default="experiments/pretrain_run01")
    parser.add_argument("--resume")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--steps", type=int)
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    for key in ("seed", "steps"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    print(json.dumps(train(config, args.data, args.output, args.resume), indent=2))
