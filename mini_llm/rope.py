import torch


def apply_rope(x, offset=0, base=10000.0):
    """x: [B,H,T,D]. Adjacent coordinate pairs rotate; cache offset is absolute."""
    dimension = x.shape[-1]
    if dimension % 2:
        raise ValueError("RoPE head dimension must be even")
    frequencies = base ** (
        -torch.arange(0, dimension, 2, device=x.device, dtype=torch.float32) / dimension
    )
    angles = (
        torch.arange(offset, offset + x.shape[-2], device=x.device)[:, None]
        * frequencies
    )
    cosine, sine = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
    # 将相邻两个坐标看成二维向量，按位置给定的角度旋转。旋转不改变长度。
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack(
        (even * cosine - odd * sine, even * sine + odd * cosine), -1
    ).flatten(-2)
