import argparse
import json
import time

import torch
from peft import PeftModel

from researchpilot_rl.io import DATA, read_jsonl, write_json, write_jsonl
from researchpilot_rl.tools.registry import SCHEMAS
from researchpilot_rl.train.common import load_base, prompt_ids


def score_response(text, expected):
    try:
        actual = json.loads(text)
        if set(actual) != {"name", "arguments"}:
            raise ValueError("Unexpected keys")
        name = actual["name"]
        if name not in SCHEMAS:
            raise ValueError("Unknown tool")
        SCHEMAS[name].model_validate(actual["arguments"])
        target = json.loads(expected)
        return dict(
            schema_valid=1.0,
            name_accuracy=float(name == target["name"]),
            arguments_accuracy=float(actual["arguments"] == target["arguments"]),
            exact=float(actual == target),
        )
    except (ValueError, TypeError, KeyError):
        return dict(
            schema_valid=0.0, name_accuracy=0.0, arguments_accuracy=0.0, exact=0.0
        )


@torch.no_grad()
def evaluate(
    adapter=None,
    output="reports/tool_schema_base",
    model_path="data/models/qwen",
    limit=50,
):
    torch.set_num_threads(4)
    model, tokenizer, device = load_base(model_path)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter, local_files_only=True)
    model.eval()
    model.config.use_cache = True
    records = [
        row
        for row in read_jsonl(DATA / "tool_sft.jsonl")
        if row["split"] == "validation"
    ][:limit]
    predictions, t0 = [], time.perf_counter()
    for index, row in enumerate(records):
        ids = torch.tensor([prompt_ids(tokenizer, row["prompt"])], device=device)
        outputs = model.generate(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=128,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        text = tokenizer.decode(
            outputs[0, ids.shape[1] :], skip_special_tokens=True
        ).strip()
        predictions.append(
            dict(
                id=row["id"],
                response=text,
                expected=row["response"],
                **score_response(text, row["response"]),
            )
        )
        if (index + 1) % 10 == 0:
            print(f"Evaluated {index + 1}/{len(records)}", flush=True)
    summary = {
        key: sum(row[key] for row in predictions) / len(predictions)
        for key in ["schema_valid", "name_accuracy", "arguments_accuracy", "exact"]
    }
    summary.update(
        count=len(records),
        adapter=adapter,
        seconds=time.perf_counter() - t0,
        invalid_call_rate=1 - summary["schema_valid"],
    )
    write_json(output + ".json", summary)
    write_jsonl(output + ".jsonl", predictions)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter")
    parser.add_argument("--output", default="reports/tool_schema_base")
    parser.add_argument("--limit", type=int, default=50)
    args = parser.parse_args()
    print(evaluate(args.adapter, args.output, limit=args.limit))
