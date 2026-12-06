import torch
from torch import nn
from torch.distributions import Categorical

from researchpilot_rl.rl.state import OBS_DIM


class ActorCritic(nn.Module):
    def __init__(self, obs_dim=OBS_DIM, actions=5, hidden=64, budget_embedding=False):
        super().__init__()
        self.budget_embedding = nn.Embedding(9, 8) if budget_embedding else None
        self.body = nn.Sequential(
            nn.Linear(obs_dim + (8 if budget_embedding else 0), hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
        )
        self.policy = nn.Linear(hidden, actions)
        self.value = nn.Linear(hidden, 1)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, 2**0.5)
                nn.init.zeros_(module.bias)
        nn.init.orthogonal_(self.policy.weight, 0.01)
        nn.init.orthogonal_(self.value.weight, 1.0)

    def forward(self, observations, masks):
        if not masks.bool().any(-1).all():
            raise ValueError("At least one action must be legal")
        if self.budget_embedding is not None:
            # 预算比例量化为0..8桶并学习8维表示；不是把token embedding复用于工具。
            bucket = (observations[..., 0] * 8).round().long().clamp(0, 8)
            observations = torch.cat((observations, self.budget_embedding(bucket)), -1)
        encoded = self.body(observations)
        logits = self.policy(encoded).masked_fill(~masks.bool(), -1e9)
        return Categorical(logits=logits), self.value(encoded).squeeze(-1)


class LearnedPolicy:
    def __init__(self, model, include_history=True):
        self.model, self.include_history = model.eval(), include_history

    @torch.no_grad()
    def __call__(self, state):
        observation = torch.from_numpy(state.features(self.include_history)).unsqueeze(
            0
        )
        mask = torch.from_numpy(state.action_mask()).unsqueeze(0)
        distribution, _ = self.model(observation, mask)
        return distribution.probs.argmax(-1).item()

    @classmethod
    def load(cls, checkpoint):
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        from researchpilot_rl.io import DATA, sha256

        if payload["qa_sha256"] != sha256(DATA / "qa.jsonl"):
            raise ValueError(
                "Policy was trained with a different QA manifest; rebuild/evaluate matching artifacts"
            )
        model = ActorCritic(
            hidden=payload["config"]["hidden"],
            budget_embedding=payload["config"].get("budget_embedding", False),
        )
        model.load_state_dict(payload["model"])
        return cls(model, payload["config"].get("include_history", True))
