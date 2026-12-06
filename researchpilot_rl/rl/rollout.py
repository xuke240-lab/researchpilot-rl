import numpy as np
import torch


@torch.no_grad()
def collect_rollout(env, examples, model, min_steps, rng):
    rows, episodes = [], []
    # Finish each episode: a budget-exhausted task has no remaining future value.
    while len(rows) < min_steps:
        example = examples[int(rng.integers(len(examples)))]
        observation, info = env.reset(example)
        total_reward = 0
        while not env.state.done:
            mask = info["mask"]
            distribution, value = model(
                torch.from_numpy(observation).unsqueeze(0),
                torch.from_numpy(mask).unsqueeze(0),
            )
            action = distribution.sample()
            next_observation, reward, terminated, truncated, info = env.step(
                action.item()
            )
            done = terminated or truncated
            if done:
                next_value = 0.0
            else:
                _, predicted = model(
                    torch.from_numpy(next_observation).unsqueeze(0),
                    torch.from_numpy(info["mask"]).unsqueeze(0),
                )
                next_value = predicted.item()
            rows.append(
                dict(
                    observation=observation,
                    mask=mask,
                    action=action.item(),
                    logp=distribution.log_prob(action).item(),
                    reward=reward,
                    value=value.item(),
                    next_value=next_value,
                    done=done,
                    terminal=done,
                )
            )
            total_reward += reward
            observation = next_observation
        episodes.append(
            dict(
                id=example["id"],
                reward=total_reward,
                calls=env.state.calls,
                **info["metrics"],
            )
        )
    batch = {
        key: torch.as_tensor(np.asarray([row[key] for row in rows])) for key in rows[0]
    }
    return batch, episodes
