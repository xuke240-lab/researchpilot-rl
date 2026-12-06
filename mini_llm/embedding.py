import torch
from torch import nn


class TokenEmbedding(nn.Module):
    """Positions are applied by RoPE in attention; padding vectors start at zero."""

    def __init__(self, vocab_size, dim, padding_idx=256):
        super().__init__()
        self.token = nn.Embedding(vocab_size, dim, padding_idx=padding_idx)

    def forward(self, ids):
        if ids.ndim != 2 or ids.dtype != torch.long:
            raise ValueError("Token ids must be int64 [batch, time]")
        return self.token(ids)
