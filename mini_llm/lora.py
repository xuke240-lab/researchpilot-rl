import math

import torch
from torch import nn
from torch.nn import functional as F


class LoRALinear(nn.Module):
    """D29：输出 Wx + (alpha/r)BAx，只训练低秩 A/B。

    A:[r,in]，B:[out,r]；B 从零开始保证插入时等价于原模型。
    第一步 A 的梯度可能为零，这是 B=0 的数学结果，不是冻结错误。
    merge 用于推理；合并状态不要继续训练 adapter。
    """

    def __init__(self, base: nn.Linear, rank=4, alpha=8):
        super().__init__()
        if rank < 1:
            raise ValueError("rank must be positive")
        self.base, self.scale, self.merged = base, alpha / rank, False
        self.base.requires_grad_(False)
        self.A = nn.Parameter(
            torch.empty(
                rank,
                base.in_features,
                device=base.weight.device,
                dtype=base.weight.dtype,
            )
        )
        self.B = nn.Parameter(
            torch.zeros(
                base.out_features,
                rank,
                device=base.weight.device,
                dtype=base.weight.dtype,
            )
        )
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        return (
            self.base(x)
            if self.merged
            else self.base(x) + F.linear(F.linear(x, self.A), self.B) * self.scale
        )

    @torch.no_grad()
    def merge(self):
        if not self.merged:
            self.base.weight.add_(self.B @ self.A, alpha=self.scale)
            self.merged = True

    @torch.no_grad()
    def unmerge(self):
        if self.merged:
            self.base.weight.sub_(self.B @ self.A, alpha=self.scale)
            self.merged = False
