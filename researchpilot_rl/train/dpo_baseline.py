"""Minimal real reference-policy DPO, response-only summed log probabilities."""

import argparse
import json
import random

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch.nn import functional as F

from researchpilot_rl.io import DATA, read_jsonl, write_json, write_jsonl
from researchpilot_rl.train.common import (
    encode_example,
    load_base,
    sequence_log_probability,
)
from src.train.checkpoint import seed_everything


def dpo_loss(
    policy_chosen, policy_rejected, reference_chosen, reference_rejected, beta=0.1
):
    """D34：比较“偏好差距相对冻结参考策略增加多少”，不是只提高 chosen 概率。"""
    if beta <= 0:
        raise ValueError("beta must be positive")
    margin = (policy_chosen - policy_rejected) - (reference_chosen - reference_rejected)
    return -F.logsigmoid(beta * margin).mean()


def train(
    adapter="experiments/sft_run01/adapter",
    steps=20,
    output="experiments/dpo_run01",
    seed=42,
):
    seed_everything(seed)
    torch.set_num_threads(4)
    model, tokenizer, device = load_base()
    # A frozen SFT checkpoint is merged before adding a NEW preference adapter.
    # Disabling the new adapter therefore yields the SFT reference, not raw base.
    model = PeftModel.from_pretrained(
        model, adapter, local_files_only=True
    ).merge_and_unload()
    model = get_peft_model(
        model,
        LoraConfig(
            r=4,
            lora_alpha=8,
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
        [p for p in model.parameters() if p.requires_grad], lr=5e-5
    )
    records = [
        row for row in read_jsonl(DATA / "tool_sft.jsonl") if row["split"] == "train"
    ]
    rng, history, preferences = random.Random(seed), [], []
    for step in range(steps):
        row = records[rng.randrange(len(records))]
        target = json.loads(row["response"])
        wrong = (
            {"name": "Finish", "arguments": {}}
            if target["name"] != "Finish"
            else {"name": "Search", "arguments": {"query": "irrelevant"}}
        )
        rejected = {**row, "response": json.dumps(wrong)}
        chosen_batch = {
            key: value.to(device)
            for key, value in encode_example(tokenizer, row).items()
        }
        rejected_batch = {
            key: value.to(device)
            for key, value in encode_example(tokenizer, rejected).items()
        }
        model.eval()
        with torch.no_grad(), model.disable_adapter():
            reference_chosen = sequence_log_probability(model, chosen_batch)
            reference_rejected = sequence_log_probability(model, rejected_batch)
        model.train()
        policy_chosen = sequence_log_probability(model, chosen_batch)
        policy_rejected = sequence_log_probability(model, rejected_batch)
        loss = dpo_loss(
            policy_chosen, policy_rejected, reference_chosen, reference_rejected
        )
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite DPO loss")
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        history.append(
            dict(
                step=step + 1,
                loss=loss.item(),
                chosen_logp=policy_chosen.item(),
                rejected_logp=policy_rejected.item(),
                reference_chosen_logp=reference_chosen.item(),
                reference_rejected_logp=reference_rejected.item(),
            )
        )
        preferences.append(
            dict(
                id=row["id"],
                prompt=row["prompt"],
                chosen=row["response"],
                rejected=rejected["response"],
                origin="rule-generated schema preference",
            )
        )
        if step == 0 or (step + 1) % 5 == 0:
            print(history[-1], flush=True)
    model.save_pretrained(output + "/preference_adapter")
    write_jsonl(output + "/metrics.jsonl", history)
    write_jsonl(output + "/preferences.jsonl", preferences)
    result = dict(
        steps=steps,
        seed=seed,
        beta=0.1,
        reference="SFT adapter merged into frozen base; new DPO adapter disabled for reference logp",
        base_adapter=adapter,
        final_loss=history[-1]["loss"],
        limitation="20-step minimal DPO experiment on rule-generated preferences; no capability improvement claim.",
    )
    write_json(output + "/result.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=20)
    print(train(steps=parser.parse_args().steps))
