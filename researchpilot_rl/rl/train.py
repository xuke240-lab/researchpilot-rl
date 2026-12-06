import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from researchpilot_rl.io import DATA, read_jsonl, sha256, write_json
from researchpilot_rl.retrieval.hybrid import default_index
from researchpilot_rl.rl.baselines import run_episode
from researchpilot_rl.rl.env import ToolEnv
from researchpilot_rl.rl.networks import ActorCritic, LearnedPolicy
from researchpilot_rl.rl.ppo import update_ppo
from researchpilot_rl.rl.reward import RewardConfig, terminal_metrics
from researchpilot_rl.rl.rollout import collect_rollout
from src.train.checkpoint import seed_everything


def validation_score(env, examples, model):
    metrics = []
    policy = LearnedPolicy(model, env.include_history)
    for example in examples:
        answer, state = run_episode(env, example, policy)
        metrics.append(dict(**terminal_metrics(answer, example), calls=state.calls))
    return dict(
        success=sum(row["correct"] for row in metrics) / len(metrics),
        calls=sum(row["calls"] for row in metrics) / len(metrics),
    )


def train(config, output="experiments/ppo_run01"):
    seed_everything(config["seed"])
    torch.set_num_threads(1)
    rng = np.random.default_rng(config["seed"])
    examples = read_jsonl(DATA / "qa.jsonl")
    train_examples = [row for row in examples if row["split"] == "train"]
    validation_examples = [row for row in examples if row["split"] == "validation"]
    index = default_index()
    reward = RewardConfig(**config["reward"])
    env = ToolEnv(
        index, config["budget"], reward, include_history=config["include_history"]
    )
    validation_env = ToolEnv(
        index, config["budget"], reward, include_history=config["include_history"]
    )
    model = ActorCritic(
        hidden=config["hidden"], budget_embedding=config.get("budget_embedding", False)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    best_score, rows, t0 = -float("inf"), [], time.perf_counter()
    for update in range(config["updates"]):
        model.train()
        batch, episodes = collect_rollout(
            env, train_examples, model, config["rollout_steps"], rng
        )
        result = update_ppo(
            model,
            optimizer,
            batch,
            config["epochs"],
            config["minibatch"],
            entropy_coef=config["entropy_coef"],
        )
        row = dict(
            update=update + 1,
            train_success=float(np.mean([row["correct"] for row in episodes])),
            train_return=float(np.mean([row["reward"] for row in episodes])),
            avg_calls=float(np.mean([row["calls"] for row in episodes])),
            **result,
        )
        if (update + 1) % 10 == 0 or update == 0:
            validation = validation_score(validation_env, validation_examples, model)
            row.update(val_success=validation["success"], val_calls=validation["calls"])
            score = validation["success"] * 1.3 - validation["calls"] * reward.tool_cost
            if score > best_score:
                best_score = score
                torch.save(
                    dict(
                        model=model.state_dict(),
                        config=config,
                        update=update + 1,
                        qa_sha256=sha256(DATA / "qa.jsonl"),
                    ),
                    output / "best.pt",
                )
            print(row, flush=True)
        rows.append(row)
    torch.save(
        dict(
            model=model.state_dict(),
            config=config,
            update=config["updates"],
            optimizer=optimizer.state_dict(),
            torch_rng=torch.get_rng_state(),
            numpy_rng=rng.bit_generator.state,
            qa_sha256=sha256(DATA / "qa.jsonl"),
        ),
        output / "last.pt",
    )
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    result = dict(
        config=config,
        seconds=time.perf_counter() - t0,
        train_questions=len(train_examples),
        validation_questions=len(validation_examples),
        selection="best validation return; test split never used for checkpoint selection",
        qa_sha256=sha256(DATA / "qa.jsonl"),
        best_validation_score=best_score,
    )
    write_json(output / "result.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/ppo.yaml")
    parser.add_argument("--output", default="experiments/ppo_run01")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--updates", type=int)
    parser.add_argument("--no-cost", action="store_true")
    parser.add_argument("--no-grounding", action="store_true")
    parser.add_argument("--no-history", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    for key in ("seed", "updates"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    if args.no_cost:
        config["reward"]["tool_cost"] = 0.0
    if args.no_grounding:
        config["reward"]["grounding"] = 0.0
    if args.no_history:
        config["include_history"] = False
    print(train(config, args.output))
