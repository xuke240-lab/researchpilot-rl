import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SYSTEM = 'Choose the next local retrieval tool. Return exactly one JSON object with keys "name" and "arguments". Tools: Search(query), ReadChunk(chunk_id), RewriteQuery(query), Rerank(), Finish(). Do not include markdown or explanation.'


def load_base(model_path="data/models/qwen", device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, local_files_only=True, trust_remote_code=False
    )
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=False,
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        attn_implementation="sdpa",
    ).to(device)
    model.config.use_cache = False
    return model, tokenizer, device


def prompt_ids(tokenizer, prompt):
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
        tokenize=True,
        add_generation_prompt=True,
    )


def encode_example(tokenizer, row, max_length=384):
    """D30/32：prompt 参与前向但 labels=-100，只有回答 token 贡献 loss。

    attention_mask=1 是“可以看见”，labels=-100 是“不在该位置计算损失”，
    两者用途不同，不能把 prompt 的 attention_mask 也简单设成零。
    """
    prefix = prompt_ids(tokenizer, row["prompt"])
    completion = tokenizer.encode(row["response"], add_special_tokens=False) + [
        tokenizer.eos_token_id
    ]
    if len(completion) >= max_length:
        raise ValueError(
            "Response longer than context; never silently truncate a target"
        )
    prefix = prefix[-(max_length - len(completion)) :]
    return dict(
        input_ids=torch.tensor(prefix + completion).unsqueeze(0),
        labels=torch.tensor([-100] * len(prefix) + completion).unsqueeze(0),
        attention_mask=torch.ones(1, len(prefix) + len(completion), dtype=torch.long),
    )


def sequence_log_probability(model, batch):
    from torch.nn import functional as F

    logits = (
        model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
        .logits[:, :-1]
        .float()
    )
    targets = batch["labels"][:, 1:]
    mask = targets != -100
    safe_targets = targets.masked_fill(~mask, 0)
    values = (
        F.log_softmax(logits, -1).gather(-1, safe_targets.unsqueeze(-1)).squeeze(-1)
    )
    return (values * mask).sum(-1)
