import copy
import json

import numpy as np
import pytest
import torch

from researchpilot_rl.agent.answer import ABSTAIN
from researchpilot_rl.io import DATA, read_jsonl
from researchpilot_rl.retrieval.hybrid import HybridIndex
from researchpilot_rl.rl.baselines import Baseline, run_episode
from researchpilot_rl.rl.env import ToolEnv
from researchpilot_rl.rl.grpo_probe import group_advantages
from researchpilot_rl.rl.networks import ActorCritic
from researchpilot_rl.rl.ppo import clipped_policy_loss, generalized_advantage
from researchpilot_rl.rl.state import State
from researchpilot_rl.rl.trace import replay
from researchpilot_rl.train.dpo_baseline import dpo_loss


@pytest.fixture
def index():
    docs = [
        dict(
            id="a",
            title="Alpha research",
            text="Title: Alpha research\nPublication year: 2020",
            year="2020",
            first_author="Alice",
            source="https://example.org/a",
        ),
        dict(
            id="b",
            title="Beta methods",
            text="Title: Beta methods\nPublication year: 2022",
            year="2022",
            first_author="Bob",
            source="https://example.org/b",
        ),
    ]
    return HybridIndex(docs)


def test_budget_strict_and_reset_required(index):
    env = ToolEnv(index, budget=3)
    env.reset(
        {
            "question": 'Year of "Alpha research"?',
            "answer": "2020",
            "evidence_ids": ["a"],
        }
    )
    for step in range(3):
        _, reward, terminated, truncated, info = env.step("NoSuchTool")
        assert env.state.calls == step + 1
        assert reward < 0 and not terminated
    assert truncated
    with pytest.raises(RuntimeError):
        env.step(0)


def test_multihop_replay_and_state_serialization(index):
    example = dict(
        question='Who are first authors of "Alpha research" and "Beta methods"?',
        answer="Alice; Bob",
        evidence_ids=["a", "b"],
    )
    env = ToolEnv(index)
    answer, state = run_episode(env, example, Baseline("heuristic"))
    assert answer.answer == example["answer"]
    assert state.calls == 4
    assert replay(index, example["question"], state.history) == answer
    restored = State.deserialize(json.loads(json.dumps(state.serialize())))
    np.testing.assert_array_equal(restored.features(), state.features())
    forged = copy.deepcopy(state.history)
    next(row for row in forged if row["name"] == "ReadChunk")["observation"]["year"] = (
        "1900"
    )
    with pytest.raises(ValueError):
        replay(index, example["question"], forged)


def test_gold_answer_cannot_change_state_or_policy(index):
    env1, env2 = ToolEnv(index), ToolEnv(index)
    question = 'Year of "Alpha research"?'
    a, _ = env1.reset(dict(question=question, answer="2020", evidence_ids=["a"]))
    b, _ = env2.reset(dict(question=question, answer="WRONG", evidence_ids=["b"]))
    np.testing.assert_array_equal(a, b)
    for action in [0, 1]:
        np.testing.assert_array_equal(env1.step(action)[0], env2.step(action)[0])
    assert "answer" not in env1.state.serialize()
    assert env1.state.features().shape == (16,)


def test_abstention_for_unread_unknown_and_no_answer(index):
    env = ToolEnv(index)
    env.reset(dict(question='Year of "Alpha research"?'))
    env.step(4)
    assert env.answer.answer == ABSTAIN
    answer, _ = run_episode(
        env, dict(question='Year of "Unknown research"?'), Baseline("heuristic")
    )
    assert answer.answer == ABSTAIN and not answer.citations


def test_gae_terminal_and_exogenous_timeout():
    rewards, values = torch.tensor([1.0, 2.0]), torch.tensor([0.5, 0.25])
    advantages, returns = generalized_advantage(
        rewards,
        values,
        torch.tensor([0.25, 100.0]),
        torch.tensor([False, True]),
        torch.tensor([False, True]),
        gamma=1.0,
        lam=1.0,
    )
    torch.testing.assert_close(returns, torch.tensor([3.0, 2.0]))
    advantages, _ = generalized_advantage(
        torch.tensor([1.0]),
        torch.tensor([0.5]),
        torch.tensor([2.0]),
        torch.tensor([True]),
        torch.tensor([False]),
        gamma=0.9,
    )
    torch.testing.assert_close(advantages, torch.tensor([2.3]))


@pytest.mark.parametrize(
    "advantage,ratio,expected",
    [(1.0, 1.5, -1.2), (-1.0, 0.5, 0.8), (1.0, 0.5, -0.5), (-1.0, 1.5, 1.5)],
)
def test_ppo_clip_direction(advantage, ratio, expected):
    loss = clipped_policy_loss(
        torch.tensor([ratio]).log(), torch.zeros(1), torch.tensor([advantage])
    )
    assert loss.item() == pytest.approx(expected)


def test_actor_mask_and_value():
    model = ActorCritic()
    mask = torch.tensor([[False, True, False, False, True]])
    distribution, value = model(torch.zeros(1, 16), mask)
    assert value.shape == (1,)
    assert distribution.probs[0, 0] == 0
    assert distribution.probs.sum().item() == pytest.approx(1.0)
    with pytest.raises(ValueError):
        model(torch.zeros(1, 16), torch.zeros(1, 5, dtype=torch.bool))


def test_learnable_budget_and_last_three_actions(index):
    model = ActorCritic(budget_embedding=True)
    observation = torch.zeros(1, 16)
    observation[0, 0] = 0.5
    distribution, value = model(observation, torch.ones(1, 5, dtype=torch.bool))
    value.sum().backward()
    assert model.budget_embedding.weight.grad[4].abs().sum() > 0
    assert model.budget_embedding.weight.grad[0].abs().sum() == 0
    env = ToolEnv(index)
    env.reset({"question": 'Year of "Alpha research"?'})
    for action in [0, 1, 2]:
        env.step(action)
    np.testing.assert_allclose(
        env.state.features("last3_counts")[-5:], [1 / 3, 1 / 3, 1 / 3, 0, 0]
    )


def test_dpo_reference_and_group_advantages():
    zeros = torch.zeros(2)
    assert dpo_loss(zeros, zeros, zeros, zeros).item() == pytest.approx(np.log(2))
    assert dpo_loss(torch.ones(2), zeros, zeros, zeros) < dpo_loss(
        zeros, zeros, zeros, zeros
    )
    assert group_advantages([1.0, 1.0, 1.0]).tolist() == [0.0, 0.0, 0.0]
    assert group_advantages([0.0, 1.0, 2.0]).mean().item() == pytest.approx(0.0)


def test_split_groups_and_sft_unique():
    rows = read_jsonl(DATA / "qa.jsonl")
    groups = {
        split: {g for row in rows if row["split"] == split for g in row["group_ids"]}
        for split in ["train", "validation", "test"]
    }
    assert not groups["train"] & groups["test"]
    assert not groups["validation"] & (groups["train"] | groups["test"])
    assert sum(row["split"] == "test" for row in rows) == 100
    assert len({row["difficulty"] for row in rows if row["split"] == "test"}) == 3
    examples = read_jsonl(DATA / "tool_sft.jsonl")
    corpus = read_jsonl(DATA / "corpus.jsonl")
    from researchpilot_rl.retrieval.bm25 import tokenize

    assert len({" ".join(tokenize(row["title"])) for row in corpus}) == len(corpus)
    assert len({row["prompt"] for row in examples}) == len(examples)
    assert not {r["group_id"] for r in examples if r["split"] == "train"} & {
        r["group_id"] for r in examples if r["split"] == "validation"
    }
