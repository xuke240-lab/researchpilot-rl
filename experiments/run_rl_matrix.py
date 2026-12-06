"""Three fixed seeds plus predeclared ablations; checkpoint selection uses validation."""

import copy
from pathlib import Path

import yaml

from researchpilot_rl.eval.run_eval import run as evaluate
from researchpilot_rl.io import write_json
from researchpilot_rl.rl.grpo_probe import run as grpo
from researchpilot_rl.rl.train import train


def run():
    base = yaml.safe_load(Path("configs/ppo.yaml").read_text(encoding="utf-8"))
    runs = []
    for seed in [42, 43, 44]:
        config = copy.deepcopy(base)
        config["seed"] = seed
        runs.append((f"ppo_seed{seed}", config))
    for name in [
        "ablation_cost",
        "ablation_grounding",
        "state_ablation",
        "entropy_low",
        "cost_high",
        "reward_scale",
    ]:
        config = copy.deepcopy(base)
        if name == "ablation_cost":
            config["reward"]["tool_cost"] = 0.0
        if name == "ablation_grounding":
            config["reward"]["grounding"] = 0.0
        if name == "state_ablation":
            config["include_history"] = False
        if name == "entropy_low":
            config["entropy_coef"] = 0.001
        if name == "cost_high":
            config["reward"]["tool_cost"] = 0.1
        if name == "reward_scale":
            config["reward"] = {
                key: value * 0.5 for key, value in config["reward"].items()
            }
        runs.append((name, config))
    result = []
    for name, config in runs:
        output = f"experiments/{name}"
        train(config, output)
        scores = evaluate(f"reports/{name}", f"{output}/best.pt")
        result.append(dict(name=name, config=config, scores=scores))
        write_json("reports/rl_matrix.json", result)
    for budget in [2, 4, 8]:
        evaluate(
            f"reports/budget_{budget}", "experiments/ppo_seed42/best.pt", budget=budget
        )
    import shutil

    shutil.copytree(
        "experiments/ppo_seed42", "experiments/ppo_run01", dirs_exist_ok=True
    )
    grpo()
    return result


if __name__ == "__main__":
    run()
