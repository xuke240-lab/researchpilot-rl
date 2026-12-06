import argparse

import torch

from mini_llm.model import MiniLM, ModelConfig
from mini_llm.tokenizer import ByteBPE


@torch.no_grad()
def generate(
    model,
    ids,
    max_new_tokens=32,
    temperature=1.0,
    top_k=None,
    top_p=1.0,
    use_cache=True,
    eos_id=258,
):
    if temperature < 0 or not 0 < top_p <= 1 or (top_k is not None and top_k < 1):
        raise ValueError("Invalid sampling parameters")
    model.eval()
    cache = None
    finished = torch.zeros(ids.shape[0], dtype=torch.bool, device=ids.device)
    for _ in range(max_new_tokens):
        # Sliding-window RoPE is restarted for both paths at the context boundary.
        if cache is not None and cache[0][0].shape[-2] >= model.config.context:
            cache = None
        inputs = ids[:, -model.config.context :] if cache is None else ids[:, -1:]
        result = model(inputs, cache=cache, use_cache=use_cache)
        cache = result["cache"]
        logits = result["logits"][:, -1].clone()
        logits[:, 256:258] = -torch.inf  # PAD/BOS are not ordinary generated text
        if temperature == 0:
            next_token = logits.argmax(-1, keepdim=True)
        else:
            logits /= temperature
            if top_k:
                threshold = logits.topk(min(top_k, logits.shape[-1]), -1).values[:, -1:]
                logits[logits < threshold] = -torch.inf
            ordered, indices = logits.sort(-1, descending=True)
            remove = ordered.softmax(-1).cumsum(-1) - ordered.softmax(-1) >= top_p
            ordered[remove] = -torch.inf
            filtered = torch.empty_like(logits).scatter_(-1, indices, ordered)
            next_token = torch.multinomial(filtered.softmax(-1), 1)
        next_token[finished] = eos_id
        ids = torch.cat((ids, next_token), -1)
        finished |= next_token[:, 0] == eos_id
        if finished.all():
            break
    return ids


def load_model(checkpoint, device="cpu"):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = MiniLM(ModelConfig(**payload["config"]["model"]))
    model.load_state_dict(payload["model"])
    return model.to(device).eval()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="experiments/pretrain_run01/last.pt")
    parser.add_argument("--tokenizer", default="data/pretrain/tokenizer.json")
    parser.add_argument("--prompt", default="The king")
    parser.add_argument("--tokens", type=int, default=64)
    args = parser.parse_args()
    tokenizer = ByteBPE.load(args.tokenizer)
    model = load_model(args.checkpoint, "cuda" if torch.cuda.is_available() else "cpu")
    ids = torch.tensor(
        [tokenizer.encode(args.prompt)], device=next(model.parameters()).device
    )
    print(tokenizer.decode(generate(model, ids, args.tokens, top_k=30)[0].tolist()))
