import json
from pathlib import Path

import torch


def run(seed=42):
    """D03：同一网络、同一数据，分别走手算 / autograd / 数值扰动三条路线。

    先阅读下面的尺寸，再阅读 forward，最后阅读求导；这里没有优化器，
    因为今天是在核对“导数是否正确”，还没有开始“沿导数更新参数”。
    """
    torch.manual_seed(seed)
    x = torch.randn(4, 3, dtype=torch.float64)
    y = torch.randn(4, 2, dtype=torch.float64)
    w1 = torch.randn(3, 5, dtype=torch.float64, requires_grad=True)
    b1 = torch.zeros(5, dtype=torch.float64, requires_grad=True)
    w2 = torch.randn(5, 2, dtype=torch.float64, requires_grad=True)
    b2 = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    parameters = [w1, b1, w2, b2]

    def forward():
        return ((torch.tanh(x @ w1 + b1) @ w2 + b2 - y) ** 2).mean()

    # 第1层：[4,3] @ [3,5] + [5] -> [4,5]；偏置会沿 batch 维广播。
    h = torch.tanh(x @ w1 + b1)
    # MSE 对预测的导数。mean 覆盖 4×2 个输出，所以除以 y.numel()。
    delta = 2 * (h @ w2 + b2 - y) / y.numel()
    # 链式法则：先反传线性层，再乘 tanh 的局部导数 1-h²。
    dh = (delta @ w2.T) * (1 - h**2)
    manual = [x.T @ dh, dh.sum(0), h.T @ delta, delta.sum(0)]
    auto = torch.autograd.grad(forward(), parameters)
    errors = []
    for p, a, m in zip(parameters, auto, manual):
        finite = torch.zeros_like(p)
        # 数值法不依赖计算图。每次只改变一个坐标，并必须恢复原值。
        with torch.no_grad():
            for i in range(p.numel()):
                original = p.flatten()[i].item()
                p.flatten()[i] = original + 1e-6
                positive = forward().item()
                p.flatten()[i] = original - 1e-6
                negative = forward().item()
                p.flatten()[i] = original
                finite.flatten()[i] = (positive - negative) / 2e-6
        errors.append(
            dict(
                manual_max_error=(a - m).abs().max().item(),
                finite_relative_error=(
                    (finite - a).norm() / (finite.norm() + a.norm() + 1e-12)
                ).item(),
            )
        )
    return dict(
        seed=seed,
        dtype=str(x.dtype),
        device=str(x.device),
        errors=errors,
        passed=all(
            e["finite_relative_error"] < 1e-6 and e["manual_max_error"] < 1e-10
            for e in errors
        ),
    )


if __name__ == "__main__":
    result = run()
    Path("reports").mkdir(exist_ok=True)
    Path("reports/gradcheck.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, indent=2))
    assert result["passed"]
