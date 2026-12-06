from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F

from mini_llm.attention import CausalAttention
from mini_llm.embedding import TokenEmbedding
from mini_llm.layers import RMSNorm, SwiGLU


@dataclass
class ModelConfig:
    vocab_size: int = 384
    dim: int = 384
    layers: int = 6
    heads: int = 6
    context: int = 128


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.norm1, self.norm2 = RMSNorm(config.dim), RMSNorm(config.dim)
        self.attention = CausalAttention(config.dim, config.heads)
        self.ffn = SwiGLU(config.dim)

    def forward(self, x, cache=None, use_cache=False, padding_mask=None):
        attended, new_cache = self.attention(
            self.norm1(x), cache, use_cache, padding_mask
        )
        x = x + attended
        return x + self.ffn(self.norm2(x)), new_cache


class MiniLM(nn.Module):
    """D13：一个教学用 decoder，权重随机初始化，没有下载预训练权重。

    embedding -> 多个 pre-norm 残差块 -> RMSNorm -> 词表 logits。
    每个位置的 logits 用于预测“下一个”token；错位配对由 data/train 完成。
    """

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embedding = TokenEmbedding(config.vocab_size, config.dim)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.layers))
        self.norm = RMSNorm(config.dim)
        self.head = nn.Linear(config.dim, config.vocab_size, bias=False)
        self.apply(self._init)
        with torch.no_grad():
            self.embedding.token.weight[256].zero_()

    @staticmethod
    def _init(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)

    def forward(
        self, ids, targets=None, cache=None, use_cache=False, padding_mask=None
    ):
        offset = 0 if cache is None else cache[0][0].shape[-2]
        if ids.shape[1] + offset > self.config.context:
            raise ValueError(
                "Sequence exceeds context; restart cache with a cropped prompt"
            )
        x, caches = self.embedding(ids), []
        for index, block in enumerate(self.blocks):
            x, layer_cache = block(
                x, None if cache is None else cache[index], use_cache, padding_mask
            )
            caches.append(layer_cache)
        logits = self.head(self.norm(x))
        loss = (
            None
            if targets is None
            else F.cross_entropy(
                logits.flatten(0, 1), targets.flatten(), ignore_index=256
            )
        )
        return dict(logits=logits, loss=loss, cache=caches if use_cache else None)

    def configuration(self):
        return asdict(self.config)
