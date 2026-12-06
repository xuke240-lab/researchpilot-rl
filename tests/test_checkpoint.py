import random

import numpy as np
import torch

from src.train.checkpoint import load_checkpoint, save_checkpoint, seed_everything


def test_resume_exact_including_optimizer_and_rng(tmp_path):
    seed_everything(51)
    model = torch.nn.Sequential(
        torch.nn.Linear(3, 8), torch.nn.Dropout(0.2), torch.nn.Linear(8, 1)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)

    def step():
        x = torch.randn(4, 3)
        target = (
            x.sum(-1, keepdim=True) + random.random() * 0.1 + np.random.rand() * 0.1
        )
        optimizer.zero_grad()
        loss = (model(x) - target).square().mean()
        loss.backward()
        optimizer.step()
        return loss.item()

    for _ in range(4):
        step()
    save_checkpoint(tmp_path / "checkpoint.pt", model, optimizer, 4, {"seed": 51})
    expected_losses = [step() for _ in range(4)]
    expected_weights = {name: p.clone() for name, p in model.state_dict().items()}
    load_checkpoint(tmp_path / "checkpoint.pt", model, optimizer)
    assert [step() for _ in range(4)] == expected_losses
    for name, p in model.state_dict().items():
        torch.testing.assert_close(p, expected_weights[name], atol=0, rtol=0)
