import torch


def generalized_advantage(
    rewards, values, next_values, dones, terminals, gamma=0.99, lam=0.95
):
    """dones break recursion; terminals suppress bootstrap.

    For exogenous time limits pass done=True, terminal=False with a valid next_value.
    Our budget is part of task state, so budget exhaustion is a task terminal.
    """
    advantages = torch.zeros_like(rewards)
    running = torch.zeros((), dtype=rewards.dtype, device=rewards.device)
    for index in reversed(range(len(rewards))):
        # TD 误差 = 这一步实际奖励 + 下一状态估值 - 当前估值。
        delta = (
            rewards[index]
            + gamma * (~terminals[index]).to(rewards.dtype) * next_values[index]
            - values[index]
        )
        # 倒序累加，遇到 episode 边界停止，避免把另一道题的奖励串进来。
        running = delta + gamma * lam * (~dones[index]).to(rewards.dtype) * running
        advantages[index] = running
    return advantages, advantages + values


def clipped_policy_loss(new_logp, old_logp, advantages, clip=0.2):
    """D46：ratio=p_new/p_old；最小值是悲观目标，前面的负号用于最小化。

    A>0 时限制概率上涨的收益；A<0 时限制概率下降的收益。
    注意不是无论优势正负都把 ratio 硬裁剪后拿去更新。
    """
    ratio = (new_logp - old_logp).exp()
    return -torch.minimum(
        ratio * advantages, ratio.clamp(1 - clip, 1 + clip) * advantages
    ).mean()


def update_ppo(
    model,
    optimizer,
    batch,
    epochs=4,
    minibatch=64,
    clip=0.2,
    entropy_coef=0.01,
    value_coef=0.5,
    target_kl=0.03,
):
    advantages, returns = generalized_advantage(
        batch["reward"].float(),
        batch["value"].float(),
        batch["next_value"].float(),
        batch["done"].bool(),
        batch["terminal"].bool(),
    )
    # 标准化只作用于 policy advantage，value 的回归目标仍是原尺度 return。
    advantages = (advantages - advantages.mean()) / (
        advantages.std(unbiased=False) + 1e-8
    )
    n, metrics = len(advantages), []
    for _ in range(epochs):
        order = torch.randperm(n)
        stop = False
        for start in range(0, n, minibatch):
            indices = order[start : start + minibatch]
            distribution, values = model(
                batch["observation"][indices].float(), batch["mask"][indices].bool()
            )
            new_logp = distribution.log_prob(batch["action"][indices].long())
            old_logp = batch["logp"][indices].float()
            policy_loss = clipped_policy_loss(
                new_logp, old_logp, advantages[indices], clip
            )
            value_loss = (values - returns[indices]).square().mean()
            entropy = distribution.entropy().mean()
            loss = policy_loss + value_coef * value_loss - entropy_coef * entropy
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite PPO loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()
            with torch.no_grad():
                logratio = new_logp - old_logp
                kl = ((logratio.exp() - 1) - logratio).mean().item()
                clip_fraction = (
                    ((logratio.exp() - 1).abs() > clip).float().mean().item()
                )
            metrics.append(
                dict(
                    policy_loss=policy_loss.item(),
                    value_loss=value_loss.item(),
                    entropy=entropy.item(),
                    approximate_kl=kl,
                    clip_fraction=clip_fraction,
                )
            )
            if kl > target_kl:
                stop = True
                break
        if stop:
            break
    return {key: sum(row[key] for row in metrics) / len(metrics) for key in metrics[0]}
