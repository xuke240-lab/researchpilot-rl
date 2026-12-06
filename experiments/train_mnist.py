import argparse
import csv
import json
from pathlib import Path

import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision.datasets import MNIST
from torchvision.transforms import ToTensor

from src.train.checkpoint import load_checkpoint, save_checkpoint, seed_everything
from src.train.engine import run_epoch


def run(config, output, resume=None, device=None):
    seed_everything(config["seed"])
    torch.set_num_threads(4)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    dataset = MNIST("data/mnist", train=True, transform=ToTensor(), download=True)
    validation_size = config["validation_size"]
    train, validation = random_split(
        dataset,
        [len(dataset) - validation_size, validation_size],
        generator=torch.Generator().manual_seed(31415),
    )
    train_loader = DataLoader(train, batch_size=config["batch_size"], shuffle=True)
    validation_loader = DataLoader(validation, batch_size=512)
    model = nn.Sequential(
        nn.Flatten(),
        nn.Linear(784, config["hidden_size"]),
        nn.ReLU(),
        nn.Linear(config["hidden_size"], 10),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    start, rows = 0, []
    if resume:
        saved = load_checkpoint(resume, model, optimizer)
        if saved["config"] != config:
            raise ValueError("Resume configuration must match the checkpoint")
        start, rows = saved["epoch"], saved["extra"]["history"]
    best = min((row["val_loss"] for row in rows), default=float("inf"))
    if resume:
        # 恢复到另一个输出目录时，保留恢复前已选出的best，而不是从零选模。
        import shutil

        previous_best = Path(resume).parent / "best.pt"
        if not previous_best.exists():
            raise ValueError(
                "Resume also requires the adjacent best.pt for validation selection"
            )
        if previous_best.resolve() != (output / "best.pt").resolve():
            shutil.copyfile(previous_best, output / "best.pt")
    for epoch in range(start, config["epochs"]):
        train_metrics = run_epoch(model, train_loader, device, optimizer)
        validation_metrics = run_epoch(model, validation_loader, device)
        row = dict(
            epoch=epoch + 1,
            train_loss=train_metrics["loss"],
            val_loss=validation_metrics["loss"],
            val_accuracy=validation_metrics["accuracy"],
        )
        rows.append(row)
        print(json.dumps(row), flush=True)
        save_checkpoint(
            output / "last.pt", model, optimizer, epoch + 1, config, history=rows
        )
        if validation_metrics["loss"] < best:
            best = validation_metrics["loss"]
            save_checkpoint(
                output / "best.pt", model, optimizer, epoch + 1, config, history=rows
            )
    with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    # Select on validation only; test is evaluated once after model selection.
    load_checkpoint(output / "best.pt", model, restore_rng=False)
    test = MNIST("data/mnist", train=False, transform=ToTensor(), download=True)
    result = dict(
        config=config,
        device=device,
        split_seed=31415,
        test=run_epoch(model, DataLoader(test, batch_size=512), device),
    )
    (output / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    plt.plot([r["epoch"] for r in rows], [r["train_loss"] for r in rows], label="train")
    plt.plot(
        [r["epoch"] for r in rows], [r["val_loss"] for r in rows], label="validation"
    )
    plt.xlabel("Epoch")
    plt.ylabel("Cross entropy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output / "loss.png")
    plt.close()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/mlp.yaml")
    parser.add_argument("--output", default="experiments/mnist_run01")
    parser.add_argument("--resume")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.seed is not None:
        config["seed"] = args.seed
    print(run(config, args.output, args.resume))
