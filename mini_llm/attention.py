import math

import torch
from torch import nn

from mini_llm.rope import apply_rope


class CausalAttention(nn.Module):
    """D10 阅读入口：Q 是提问，K 是索引，V 是被加权汇总的内容。

    张量路线：[B,T,C] -> [B,H,T,D] -> 分数[B,H,T,T_total]
    -> 每个 query 对过去 key 的权重 -> [B,T,C]。
    """

    def __init__(self, dim, heads):
        super().__init__()
        if dim % heads or (dim // heads) % 2:
            raise ValueError("dim must divide heads with an even head dimension")
        self.heads, self.head_dim = heads, dim // heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)

    def forward(self, x, cache=None, use_cache=False, padding_mask=None):
        b, t, c = x.shape
        q, k, v = (
            self.qkv(x)
            .view(b, t, 3, self.heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        # 缓存已有 P 个 token，新 token 的位置从 P 开始，不能又从 0 开始旋转。
        offset = 0 if cache is None else cache[0].shape[-2]
        q, k = apply_rope(q, offset), apply_rope(k, offset)
        if cache is not None:
            k, v = torch.cat((cache[0], k), -2), torch.cat((cache[1], v), -2)
        # 行是 query 的绝对位置，列是 key 的绝对位置；只允许 key <= query。
        # 这比直接取一个 T×T 下三角更适合“缓存P个、新增T个”的非方形情况。
        allowed = (
            torch.arange(k.shape[-2], device=x.device)[None, :]
            <= torch.arange(offset, offset + t, device=x.device)[:, None]
        )
        allowed = allowed[None, None]
        if padding_mask is not None:
            if padding_mask.shape != (b, k.shape[-2]):
                raise ValueError("padding_mask must cover all cached and current keys")
            allowed = allowed & padding_mask[:, None, None, :].bool()
        # 除 sqrt(D) 缓和维度增大造成的点积尺度增长；softmax 沿 key 维归一化。
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        weights = torch.softmax(
            scores.float().masked_fill(~allowed, -torch.inf), -1
        ).to(q.dtype)
        weights = torch.nan_to_num(weights)  # fully padded query has zero attention
        result = (weights @ v).transpose(1, 2).contiguous().view(b, t, c)
        return self.out(result), ((k, v) if use_cache else None)
