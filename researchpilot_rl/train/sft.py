import argparse
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model

from researchpilot_rl.io import DATA, read_jsonl, sha256, write_json, write_jsonl
from researchpilot_rl.train.common import encode_example, load_base
from src.train.checkpoint import seed_everything


@torch.no_grad()
def validation_loss(model, rows):
    model.eval()
    result = sum(model(**row).loss.item() for row in rows) / len(rows)
    model.train()
    return result


def train(
    output="experiments/sft_run01",
    model_path="data/models/qwen",
    steps=80,
    seed=42,
    accumulation=4,
    resume=None,
):
    seed_everything(seed)
    torch.set_num_threads(4)
    records = read_jsonl(DATA / "tool_sft.jsonl")
    train_rows = [row for row in records if row["split"] == "train"]
    validation_rows = [row for row in records if row["split"] == "validation"]
    if {r["group_id"] for r in train_rows} & {r["group_id"] for r in validation_rows}:
        raise ValueError("SFT group leakage")
    model, tokenizer, device = load_base(model_path)
    if resume:
        model = PeftModel.from_pretrained(
            model,
            str(Path(resume) / "adapter"),
            is_trainable=True,
            local_files_only=True,
        )
    else:
        model = get_peft_model(
            model,
            LoraConfig(
                r=8,
                lora_alpha=16,
                target_modules=["q_proj", "v_proj"],
                lora_dropout=0.0,
                bias="none",
                task_type="CAUSAL_LM",
            ),
        )
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=2e-4
    )
    encoded_train = [
        {key: value.to(device) for key, value in encode_example(tokenizer, row).items()}
        for row in train_rows
    ]
    # Fixed validation subset for checkpoint loss; all 50 examples evaluated by generation separately.
    encoded_validation = [
        {key: value.to(device) for key, value in encode_example(tokenizer, row).items()}
        for row in validation_rows[::5]
    ]
    rng = random.Random(seed)
    start, history = 0, []
    if resume:
        saved = torch.load(
            Path(resume) / "training_state.pt", map_location="cpu", weights_only=False
        )
        optimizer.load_state_dict(saved["optimizer"])
        rng.setstate(saved["sampler_rng"])
        torch.set_rng_state(saved["torch_rng"])
        if device == "cuda":
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
        start, history = saved["step"], saved["history"]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    initial = validation_loss(model, encoded_validation)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for step in range(start, steps):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for _ in range(accumulation):
            batch = encoded_train[rng.randrange(len(encoded_train))]
            loss = model(**batch).loss
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite SFT loss")
            (loss / accumulation).backward()
            loss_sum += loss.item() / accumulation
        norm = torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], 1.0
        )
        optimizer.step()
        if step == start or (step + 1) % 10 == 0:
            row = dict(
                step=step + 1,
                train_loss=loss_sum,
                val_loss=validation_loss(model, encoded_validation),
                grad_norm=float(norm),
            )
            history.append(row)
            print(row, flush=True)
    final = validation_loss(model, encoded_validation)
    model.save_pretrained(output / "adapter")
    tokenizer.save_pretrained(output / "adapter")
    torch.save(
        dict(
            optimizer=optimizer.state_dict(),
            sampler_rng=rng.getstate(),
            torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if device == "cuda" else None,
            step=steps,
            history=history,
        ),
        output / "training_state.pt",
    )
    result = dict(
        seed=seed,
        steps=steps,
        accumulation=accumulation,
        device=device,
        base_model=model_path,
        train_count=len(train_rows),
        validation_count=len(validation_rows),
        trainable_parameters=sum(
            p.numel() for p in model.parameters() if p.requires_grad
        ),
        total_parameters=sum(p.numel() for p in model.parameters()),
        initial_val_loss=initial,
        final_val_loss=final,
        peak_cuda_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else 0,
        seconds=time.perf_counter() - t0,
        data_sha256=sha256(DATA / "tool_sft.jsonl"),
        limitation="Templated local tool-call schema task, not general tool-use reasoning.",
    )
    write_json(output / "result.json", result)
    write_jsonl(output / "metrics.jsonl", history)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="experiments/sft_run01")
    parser.add_argument("--model", default="data/models/qwen")
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume")
    args = parser.parse_args()
    print(train(args.output, args.model, args.steps, args.seed, resume=args.resume))
