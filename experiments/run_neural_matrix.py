import copy
from pathlib import Path

import yaml

from experiments.train_mnist import run as mnist
from mini_llm.inference_cache import benchmark
from mini_llm.train import train as mini_train
from researchpilot_rl.io import write_json


def run():
    config = yaml.safe_load(Path("configs/mlp.yaml").read_text(encoding="utf-8"))
    mnist_rows = []
    for seed in [42, 43, 44]:
        current = {**config, "seed": seed}
        mnist_rows.append(mnist(current, f"experiments/mnist_seed{seed}"))
        write_json("reports/mnist_matrix.json", mnist_rows)
    base = yaml.safe_load(Path("configs/mini_llm.yaml").read_text(encoding="utf-8"))
    variants = []
    for seed in [42, 43, 44]:
        current = copy.deepcopy(base)
        current["seed"] = seed
        variants.append((f"mini_seed{seed}", current))
    heads = copy.deepcopy(base)
    heads["model"]["heads"] = 3
    context = copy.deepcopy(base)
    context["model"]["context"] = 64
    context["steps"] = 600  # Equal total training tokens, different context/step count.
    variants.extend([("mini_heads3", heads), ("mini_context64", context)])
    rows = []
    for name, config in variants:
        result = mini_train(config, output=f"experiments/{name}")
        rows.append(dict(name=name, **result))
        write_json("reports/mini_matrix.json", rows)
    write_json(
        "reports/cache_benchmark.json", benchmark("experiments/mini_seed42/last.pt")
    )
    import shutil

    shutil.copytree(
        "experiments/mini_seed42", "experiments/pretrain_run01", dirs_exist_ok=True
    )
    return rows


if __name__ == "__main__":
    run()
