"""轻量教学入口：先预测，再运行；默认仅显示当天阅读页。"""

import argparse
import json
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def show_json(path):
    path = ROOT / path
    if not path.exists():
        print(f"尚无实测文件：{path}。请先按README生成，不能把此状态当已完成。")
        return
    content = json.loads(path.read_text(encoding="utf-8"))
    print(json.dumps(content, ensure_ascii=False, indent=2)[:7000])


def demo(day):
    import torch

    torch.set_num_threads(2)
    torch.manual_seed(42)
    if day == 1:
        import runpy

        runpy.run_module("src.check_env", run_name="__main__")
    elif day == 2:
        from src.data.jsonl_io import read_jsonl, write_jsonl

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "examples.jsonl"
            write_jsonl(path, [{"id": "1", "text": "你好"}])
            print(read_jsonl(path))
            try:
                write_jsonl(path, [{"id": "2", "text": " "}])
            except ValueError as error:
                print("预期异常：", error)
            print("旧文件仍在：", read_jsonl(path))
    elif day == 3:
        from experiments.gradcheck import run

        print(json.dumps(run(), indent=2))
        print("请解释：为什么每个参数都要恢复原值？")
    elif day in [8, 9, 10, 11, 12, 13, 15, 18, 29]:
        from mini_llm.tokenizer import ByteBPE
        from mini_llm.model import MiniLM, ModelConfig
        from mini_llm.rope import apply_rope
        from mini_llm.layers import RMSNorm
        from mini_llm.lora import LoRALinear

        if day == 8:
            tokenizer = ByteBPE.train(["hello hello 世界"], 270)
            ids = tokenizer.encode("你好 hello", True, True)
            print(
                "IDs:", ids, "还原:", tokenizer.decode(ids), "合并:", tokenizer.merges
            )
        elif day == 9:
            from mini_llm.embedding import TokenEmbedding

            ids = torch.tensor([[1, 2, 3], [4, 5, 256]])
            print("输入:", ids.shape, "嵌入:", TokenEmbedding(280, 16)(ids).shape)
        elif day == 11:
            x = torch.randn(1, 2, 3, 8)
            y = apply_rope(x)
            print("原norm:", x.norm(dim=-1), "旋转后:", y.norm(dim=-1))
        elif day == 12:
            x = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
            print("x:", x, "RMSNorm:", RMSNorm(4)(x), "2x:", RMSNorm(4)(2 * x))
        elif day == 15:
            tokens = torch.tensor([10, 11, 12, 13])
            print("input:", tokens[:-1], "target:", tokens[1:])
        elif day == 18:
            logits = torch.tensor([1.0, 2.0, 3.0])
            for temperature in [0.5, 1.0, 2.0]:
                print("温度", temperature, "概率", (logits / temperature).softmax(-1))
        elif day == 29:
            layer = LoRALinear(torch.nn.Linear(7, 5), rank=2)
            print(
                "A/B:",
                layer.A.shape,
                layer.B.shape,
                "新增参数:",
                layer.A.numel() + layer.B.numel(),
            )
            x = torch.randn(2, 7)
            before = layer(x)
            layer.merge()
            print("初始merge输出一致:", torch.allclose(before, layer(x)))
        else:
            model = MiniLM(
                ModelConfig(vocab_size=280, dim=32, layers=2, heads=4, context=16)
            ).eval()
            ids = torch.randint(0, 250, (2, 8))
            result = model(ids)
            print("IDs:", ids.shape, "logits:", result["logits"].shape)
            if day == 10:
                changed = ids.clone()
                changed[:, 5:] = 5
                print(
                    "改未来token，过去logits一致:",
                    torch.allclose(
                        result["logits"][:, :5], model(changed)["logits"][:, :5]
                    ),
                )
    elif day in [23, 26, 37, 38, 39, 40, 41]:
        from researchpilot_rl.io import DATA, read_jsonl
        from researchpilot_rl.retrieval.hybrid import default_index
        from researchpilot_rl.rl.env import ToolEnv
        from researchpilot_rl.rl.baselines import Baseline, run_episode

        index = default_index()
        example = next(
            row for row in read_jsonl(DATA / "qa.jsonl") if row["split"] == "test"
        )
        print("问题：", example["question"])
        if day == 23:
            print(index.bm25.search(example["question"], 5))
            return
        env = ToolEnv(index, budget=3 if day == 38 else 8)
        env.reset(example)
        print("初始特征：", env.state.features())
        answer, state = run_episode(env, example, Baseline("heuristic"))
        for event in state.history:
            print(
                event["name"],
                "calls=",
                event["calls"],
                "reward=",
                event["reward_components"],
            )
        print("答案：", answer.model_dump(), "终态特征：", state.features())
        if day == 38:
            try:
                env.step(0)
            except RuntimeError as error:
                print("预期异常：", error)
    elif day in [44, 46, 61, 34]:
        if day == 44:
            from researchpilot_rl.rl.networks import ActorCritic

            distribution, value = ActorCritic()(
                torch.zeros(1, 16), torch.tensor([[True, False, True, False, True]])
            )
            print("动作概率:", distribution.probs, "value:", value)
        elif day == 46:
            from researchpilot_rl.rl.ppo import clipped_policy_loss

            for advantage, ratio in [(1.0, 1.5), (-1.0, 0.5), (1.0, 0.5), (-1.0, 1.5)]:
                print(
                    "A,ratio,loss:",
                    advantage,
                    ratio,
                    clipped_policy_loss(
                        torch.tensor([ratio]).log(),
                        torch.zeros(1),
                        torch.tensor([advantage]),
                    ).item(),
                )
        elif day == 61:
            from researchpilot_rl.rl.grpo_probe import group_advantages

            for rewards in [[0, 1, 2], [1, 1, 1]]:
                print(rewards, "优势:", group_advantages(rewards))
        else:
            from researchpilot_rl.train.dpo_baseline import dpo_loss

            zero = torch.zeros(1)
            print("策略=参考:", dpo_loss(zero, zero, zero, zero).item())
            print("提高chosen:", dpo_loss(torch.ones(1), zero, zero, zero).item())
    else:
        from teaching.curriculum import records

        lesson = records()[f"D{day:02}"]
        print("本日轻量演示：读取已有真实材料摘要，不启动训练。\n")
        for target in lesson["files"]:
            filename = target.split("#")[0]
            path = ROOT / filename
            if (
                path.suffix in {".json", ".jsonl", ".csv", ".md", ".yaml"}
                and path.exists()
            ):
                print(
                    f"--- {filename} ---\n{path.read_text(encoding='utf-8')[:2000]}\n"
                )
        print("下一步：", lesson["experiment"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("day")
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()
    day = int(args.day.upper().removeprefix("D"))
    if not 1 <= day <= 84:
        parser.error("Day must be 1..84")
    if args.demo:
        demo(day)
    else:
        print((ROOT / f"teaching/days/D{day:02}.md").read_text(encoding="utf-8"))
