"""Trajectory-level REINFORCE group-relative probe, NOT token-level LLM GRPO."""

import argparse

import torch

from researchpilot_rl.io import DATA, read_jsonl, write_json
from researchpilot_rl.retrieval.hybrid import default_index
from researchpilot_rl.rl.env import ToolEnv
from researchpilot_rl.rl.networks import ActorCritic
from src.train.checkpoint import seed_everything


def group_advantages(rewards, eps=1e-8):
    rewards = torch.as_tensor(rewards, dtype=torch.float32)
    return (rewards - rewards.mean()) / (rewards.std(unbiased=False) + eps)


def run(seed=42, updates=20, group_size=4):
    seed_everything(seed)
    torch.set_num_threads(1)
    examples = [row for row in read_jsonl(DATA / "qa.jsonl") if row["split"] == "train"]
    env, model = ToolEnv(default_index()), ActorCritic()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0005)
    history = []
    for update in range(updates):
        rewards, logps = [], []
        example = examples[update % len(examples)]
        for _ in range(group_size):
            observation, info = env.reset(example)
            trajectory_logp, total = [], 0.0
            while not env.state.done:
                distribution, _ = model(
                    torch.from_numpy(observation).unsqueeze(0),
                    torch.from_numpy(info["mask"]).unsqueeze(0),
                )
                action = distribution.sample()
                trajectory_logp.append(distribution.log_prob(action).squeeze())
                observation, reward, _, _, info = env.step(action.item())
                total += reward
            rewards.append(total)
            logps.append(torch.stack(trajectory_logp).sum())
        advantages = group_advantages(rewards)
        loss = -(torch.stack(logps) * advantages.detach()).mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()
        history.append(
            dict(
                update=update + 1,
                rewards=rewards,
                advantages=advantages.tolist(),
                loss=loss.item(),
            )
        )
    result = dict(
        seed=seed,
        group_size=group_size,
        updates=updates,
        history=history,
        limitation="Tiny on-policy trajectory group-relative REINFORCE probe; no token clipping, KL reference or LLM-weight updates; not full GRPO.",
    )
    write_json("reports/grpo_probe.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--updates", type=int, default=20)
    print(run(updates=parser.parse_args().updates)["limitation"])
