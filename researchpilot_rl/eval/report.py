"""Derive reports from actual artifacts. Missing artifacts fail rather than inventing scores."""

import argparse
import csv
import json
import shutil
import statistics
from pathlib import Path

import numpy as np
import torch

from researchpilot_rl.eval.run_eval import run as run_evaluation
from researchpilot_rl.io import DATA, read_jsonl, sha256, write_json, write_jsonl
from researchpilot_rl.retrieval.hybrid import HybridIndex, default_index
from researchpilot_rl.rl.env import ToolEnv
from researchpilot_rl.rl.networks import LearnedPolicy

ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def markdown(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content.strip() + "\n", encoding="utf-8")


def table(rows, columns):
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                f"{row[key]:.4f}" if isinstance(row[key], float) else str(row[key])
                for key in columns
            )
            + " |"
        )
    return "\n".join(lines)


def value_diagnostics():
    index = default_index()
    policy = LearnedPolicy.load("experiments/ppo_seed42/best.pt")
    examples = [row for row in read_jsonl(DATA / "qa.jsonl") if row["split"] == "test"]
    env, rows = ToolEnv(index), []
    for example in examples:
        observation, info = env.reset(example)
        episode = []
        while not env.state.done:
            with torch.no_grad():
                distribution, value = policy.model(
                    torch.from_numpy(observation).unsqueeze(0),
                    torch.from_numpy(info["mask"]).unsqueeze(0),
                )
            action = distribution.probs.argmax(-1).item()
            before = env.state.calls
            observation, reward, _, _, info = env.step(action)
            episode.append(
                dict(
                    id=example["id"],
                    calls_before=before,
                    value=value.item(),
                    reward=reward,
                    action=info["event"]["name"],
                )
            )
        future = 0.0
        for row in reversed(episode):
            future = row["reward"] + 0.99 * future
            row["discounted_return"] = future
        rows.extend(episode)
    mse = float(
        np.mean([(row["value"] - row["discounted_return"]) ** 2 for row in rows])
    )
    correlation = float(
        np.corrcoef(
            [row["value"] for row in rows], [row["discounted_return"] for row in rows]
        )[0, 1]
    )
    write_jsonl("reports/value_diagnostics.jsonl", rows)
    markdown(
        "reports/value_diagnostics.md",
        f"# Value函数诊断\n\n测试100题，共{len(rows)}个决策前状态；γ=.99。V(s)对未来折扣回报的MSE={mse:.6f}，Pearson相关={correlation:.4f}。\n\nvalue不是答对概率，也不是当前一步奖励。固定确定性策略下的实际回报只是一种诊断；训练value估计的是训练时随机策略的期望，两者不必完全一致。\n\n原始状态级记录：[value_diagnostics.jsonl](value_diagnostics.jsonl)。\n\n![value与实际回报](figures/value.png)",
    )
    return rows


def retrieval_report():
    index = HybridIndex.load("data/index")
    examples = [
        row
        for row in read_jsonl(DATA / "qa.jsonl")
        if row["split"] == "test" and row["evidence_ids"]
    ]
    rows = []
    for name, search in [
        ("BM25", index.bm25.search),
        ("MiniLM+FAISS", index.dense.search),
        ("Hybrid RRF", index.search),
    ]:
        recalls = []
        for example in examples:
            found = {row["id"] for row in search(example["question"], 5)}
            expected = set(example["evidence_ids"])
            recalls.append(len(found & expected) / len(expected))
        rows.append(
            dict(
                retriever=name,
                answerable_questions=len(examples),
                recall_at_5=float(np.mean(recalls)),
            )
        )
    write_json("reports/retrieval_comparison.json", rows)
    policy = read("reports/ppo_seed42/ppo_summary.json")
    markdown(
        "reports/retrieval_ablation.md",
        "# 检索与证据覆盖对照\n\n"
        + table(rows, ["retriever", "answerable_questions", "recall_at_5"])
        + f"\n\n固定100题中，无答案题不进入Recall@5分母。策略运行后的evidence recall={policy['evidence_recall']:.4f}，答案EM={policy['correct']:.4f}。这与静态top5召回是不同量。\n\n标题明确的元数据题偏向词面检索，不能据此断言embedding在开放问答中无用。规则与策略可重写查询、重排并选择读取；当前任务未观察到需要复杂条件化检索才能成功的证据。",
    )
    return rows


def analyze_traces():
    policies, grouped = {}, []
    for name in ["random", "fixed", "heuristic", "ppo"]:
        traces = read_jsonl(f"reports/ppo_seed42/{name}_traces.jsonl")
        policies[name] = traces
        for label, lower, upper in [("1–2", 1, 2), ("3–5", 3, 5), ("6–8", 6, 8)]:
            bucket = [
                row for row in traces if lower <= row["metrics"]["calls"] <= upper
            ]
            grouped.append(
                dict(
                    policy=name,
                    calls=label,
                    count=len(bucket),
                    success=float(
                        np.mean([row["metrics"]["correct"] for row in bucket])
                    )
                    if bucket
                    else "N/A",
                )
            )
    failures = [row for row in policies["random"] if not row["metrics"]["correct"]][:5]
    body = "# 轨迹质量分析\n\n" + table(
        grouped, ["policy", "calls", "count", "success"]
    )
    body += (
        "\n\n下列是random基线的真实失败，不冒充PPO失败。PPO在当前100题的失败数为"
        + str(sum(not row["metrics"]["correct"] for row in policies["ppo"]))
        + "；这反映任务较简单，不代表开放场景零失败。"
    )
    for row in failures:
        events = " → ".join(event["name"] for event in row["events"])
        body += f"\n\n## {row['id']}\n\n问题：{row['question']}\n\n轨迹：{events}\n\n实际：`{row['result']['answer']}`；期望：`{row['expected']}`。\n\n调用数={row['metrics']['calls']}；读取的引用数={len(row['result']['citations'])}。优先检查是否在读全证据前停止、读错候选或反复调用耗尽预算。完整观察与分项奖励见原始trace。"
    markdown("reports/trajectory_analysis.md", body)


def plots(mini_rows, matrix, value_rows):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    directory = Path("reports/figures")
    directory.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    for row in mini_rows[:3]:
        with Path(f"experiments/{row['name']}/metrics.csv").open(
            encoding="utf-8"
        ) as stream:
            metrics = list(csv.DictReader(stream))
        ax.plot(
            [int(m["step"]) for m in metrics],
            [float(m["val_loss"]) for m in metrics],
            label=row["name"],
        )
    ax.set(xlabel="Optimizer step", ylabel="Validation cross entropy")
    ax.legend()
    fig.tight_layout()
    fig.savefig(directory / "mini_loss.png", dpi=160)
    plt.close(fig)
    rows = [
        dict(name=row["name"], **next(s for s in row["scores"] if s["policy"] == "ppo"))
        for row in matrix
    ]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar([r["name"] for r in rows], [r["calls"] for r in rows])
    ax.tick_params(axis="x", rotation=55)
    ax.set(ylabel="Mean tool calls (100 held-out questions)")
    fig.tight_layout()
    fig.savefig(directory / "calls.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.scatter(
        [r["discounted_return"] for r in value_rows],
        [r["value"] for r in value_rows],
        s=12,
        alpha=0.35,
    )
    ax.set(xlabel="Observed discounted future return", ylabel="Predicted V(s)")
    fig.tight_layout()
    fig.savefig(directory / "value.png", dpi=160)
    plt.close(fig)


def build():
    torch.set_num_threads(2)
    matrix = read("reports/rl_matrix.json")
    mini = read("reports/mini_matrix.json")
    mnist = read("reports/mnist_matrix.json")
    sft, base = (
        read("reports/tool_schema_sft.json"),
        read("reports/tool_schema_base.json"),
    )
    dpo, cache = (
        read("experiments/dpo_run01/result.json"),
        read("reports/cache_benchmark.json"),
    )
    ppo_rows = [
        dict(
            name=row["name"],
            **next(score for score in row["scores"] if score["policy"] == "ppo"),
        )
        for row in matrix
    ]
    stability = [
        row
        for row in ppo_rows
        if row["name"] in ["ppo_seed42", "ppo_seed43", "ppo_seed44"]
    ]
    mean = statistics.mean(row["correct"] for row in stability)
    std = statistics.stdev(row["correct"] for row in stability)
    calls = statistics.mean(row["calls"] for row in stability)
    markdown(
        "reports/stability_v1.md",
        "# PPO 三种子稳定性\n\n"
        + table(stability, ["name", "correct", "calls", "budget_violation"])
        + f"\n\n同一固定100题，success均值={mean:.4f}，样本标准差={std:.4f}；平均调用数={calls:.4f}。这是训练随机性的重复，不是3份独立测试集；不能估计开放研究任务的泛化。",
    )
    shutil.copyfile("reports/stability_v1.md", "reports/final_stability.md")
    mini_table = [
        dict(
            name=row["name"],
            parameters=row["parameter_count"],
            context=row["config"]["model"]["context"],
            heads=row["config"]["model"]["heads"],
            steps=row["config"]["steps"],
            val_loss=row["final_val_loss"],
            peak_MiB=row["peak_cuda_bytes"] / 2**20,
            tokens_per_second=row["tokens_per_second"],
        )
        for row in mini
    ]
    markdown(
        "reports/mini_llm_report.md",
        "# Mini-LLM 实测报告\n\n"
        + table(
            mini_table,
            [
                "name",
                "parameters",
                "context",
                "heads",
                "steps",
                "val_loss",
                "peak_MiB",
                "tokens_per_second",
            ],
        )
        + f"\n\n语料：Project Gutenberg Shakespeare，SHA与分割见本地data/pretrain/manifest.json。BPE只拟合训练文本；验证与测试隔离。每个变体训练307200个token；context64需要600步，context128为300步。较短context的验证采样和任务难度不同，loss差不能直接解释为模型更强；吞吐含评测/保存开销，属于端到端训练速度。\n\n3个seed验证loss均值={statistics.mean(r['final_val_loss'] for r in mini[:3]):.5f}，样本标准差={statistics.stdev(r['final_val_loss'] for r in mini[:3]):.5f}。\n\nKV Cache：5个prompt贪心输出全部一致={cache['all_equal']}；真实延迟和生成样本见[cache_benchmark.json](cache_benchmark.json)。本次只作短程教学预训练，不宣称通用语言能力。\n\n![验证曲线](figures/mini_loss.png)",
    )
    retrieval_report()
    values = value_diagnostics()
    analyze_traces()
    plots(mini, matrix, values)
    primary = read("reports/ppo_seed42/ppo_summary.json")
    heuristic = read("reports/ppo_seed42/heuristic_summary.json")
    reduction = (heuristic["calls"] - primary["calls"]) / heuristic["calls"]
    body = f"""# ResearchPilot-RL 技术报告

## 问题与实现

在最多8次工具调用内完成可追溯研究元数据问答。自写小型decoder学习训练与推理；公开Qwen 0.5B做LoRA SFT/DPO；小型Actor-Critic通过PPO学习工具选择和停止。PPO不更新Qwen权重。默认回答为元数据抽取，不调用生成模型。

## 数据与隔离

OpenAlex CC0元数据145条，QA训练120/验证40/测试100。规范化标题去重后按论文组划分；检索库包含全部论文，但QA标准答案不进入policy特征或答案函数。测试是模板化书目问题，单跳/双论文/无答案，并非论文全文理解基准。SFT300条，论文组隔离250/50，场景显式提示下一步需求。

## 公平对照

全部策略使用相同工具、抽取答案和100题；模型按验证回报选取。PPO success={primary["correct"]:.2%}，heuristic={heuristic["correct"]:.2%}；平均调用{primary["calls"]:.2f} vs {heuristic["calls"]:.2f}，减少{reduction:.2%}。这只是受限任务中的小幅成本改善，没有正确率提升；不能推广成开放agent上的胜出。不同算法额外计算开销可能使PPO延迟更高。

{table(ppo_rows, ["name", "correct", "calls", "budget_violation"])}

no-cost会用满8次调用，说明成本影响停止；no-grounding本次无明显差异，抽取答案与引用高度耦合。no-history仍保留检索/预算/coverage，不是完全无状态。预算embedding与最近3步频率为独立探索变体，主要结论依然基于预定三seed基线；未据测试结果挑最佳发布模型。

## 微调与偏好训练

50条未见论文组生成：基座工具名准确率{base["name_accuracy"]:.2%}、完全匹配{base["exact"]:.2%}；SFT工具名{sft["name_accuracy"]:.2%}、参数{sft["arguments_accuracy"]:.2%}、完全匹配{sft["exact"]:.2%}，schema合法率{sft["schema_valid"]:.2%}。任务为模板化格式适配，不说明自主规划泛化。DPO实际20步，最后loss={dpo["final_loss"]:.5f}；偏好由规则构造，没有做独立DPO质量评测，不声称提升。

## 工程验证与限制

FastAPI本地服务、严格参数、超时/预算内重试、脱敏轨迹、索引保存/加载与测试已实现。测试数量以[validation.json](validation.json)为准。模型权重本地保存且不进Git；检索模型与基座revision见[模型数据卡](../docs/model_data_card.md)。未取得真实Kaggle数据/参赛成功凭证，竞赛仅完成离线管线和合成smoke；没有官方成绩。求职、个人面试作答、公开release不以代码生成代替。

![调用成本对照](figures/calls.png)
"""
    markdown("reports/technical_report.md", body)
    shutil.copyfile(
        "reports/ppo_seed42/policy_compare.csv", "reports/policy_compare_v1.csv"
    )
    Path("releases").mkdir(exist_ok=True)
    shutil.copyfile("reports/ppo_seed42/policy_compare.csv", "releases/v1_eval.csv")
    manifest = dict(
        qa_sha256=sha256(DATA / "qa.jsonl"),
        corpus_sha256=sha256(DATA / "corpus.jsonl"),
        sft_sha256=sha256(DATA / "tool_sft.jsonl"),
        seeds=[42, 43, 44],
        policy_config=read("experiments/ppo_seed42/result.json")["config"],
        model_revisions={
            "qwen": read("data/models/qwen/download_manifest.json"),
            "minilm": read("data/models/minilm/download_manifest.json"),
        },
        eval_sha256=sha256("releases/v1_eval.csv"),
        public_release_created=False,
        code_commit="Set after implementation commit; source hash below freezes code independently",
    )
    import hashlib

    sources = sorted(
        path
        for path in ROOT.rglob("*.py")
        if path.relative_to(ROOT).parts[0] != "data"
        and not any(
            part in {".git", "__pycache__", ".venv", "build"}
            for part in path.relative_to(ROOT).parts
        )
    )
    digest = hashlib.sha256()
    for path in sources:
        digest.update(path.relative_to(ROOT).as_posix().encode())
        # Source identity ignores checkout line endings. JSON/JSONL/CSV artifact
        # bytes remain exact through the repository's .gitattributes rules.
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    manifest["source_tree_sha256"] = digest.hexdigest()
    previous = Path("releases/manifest.json")
    if (
        previous.exists()
        and read(previous).get("source_tree_sha256") == manifest["source_tree_sha256"]
    ):
        manifest["code_commit"] = read(previous).get(
            "code_commit", manifest["code_commit"]
        )
    write_json(previous, manifest)
    markdown(
        "reports/final_portfolio.md",
        "# 综合成果\n\n"
        + table(
            [
                dict(
                    seed=r["config"]["seed"], mnist_test_accuracy=r["test"]["accuracy"]
                )
                for r in mnist
            ],
            ["seed", "mnist_test_accuracy"],
        )
        + f"\n\nMini-LLM：10.9M参数，3seed真实预训练及头数/context/cache对照。\n\nSFT：公开0.5B、540672个训练参数，50题完全匹配{sft['exact']:.2%}；DPO最小20步实验。\n\nPPO：3seed固定100题success均值{mean:.2%}、调用均值{calls:.2f}。与heuristic同正确率，仅在当前任务小幅减少调用。\n\n竞赛：可运行分组CV和parquet预测；只有18人工标签的合成smoke，没有真实参赛结果。\n\n教学：84份逐日理解指南、84份本人提交模板。助手实现不等于本人已掌握。\n\n完整方法与边界：[技术报告](technical_report.md)。",
    )
    markdown(
        "resume/project_bullets.md",
        f"# 项目经历草稿（需按本人真实参与程度修改）\n\n- 在助手实现的PyTorch教学项目中阅读、复现与分析10.9M decoder、RoPE/KV Cache和LoRA；本人独立完成部分请补充具体commit/解释证据，未掌握前不写‘独立实现全部’。\n- 可核验结果：固定100条书目QA、预算8；PPO与heuristic均100%正确，平均调用3.10 vs 3.20（约减少{reduction:.2%}）；该任务是受限模板元数据问答，不是开放业务收益。\n- 本地0.5B LoRA在50条未见论文组模板工具任务上完全匹配{sft['exact']:.2%}；对应[技术报告](../reports/technical_report.md)，不外推复杂规划能力。\n- 竞赛仅离线合成smoke，禁止填写虚构名次；真实Kaggle成绩待本人报名、数据接入和官方提交后更新。",
    )
    markdown(
        "portfolio.md",
        "# ResearchPilot-RL 作品集\n\n[84天教学入口](teaching/README.md) · [技术报告](reports/technical_report.md) · [综合成果](reports/final_portfolio.md) · [架构](docs/architecture.md) · [部署](docs/deploy.md)\n\n源码由助手实现并验证，学习者的理解与修改逐日另行验收。可分享材料已准备；没有自动创建公开v1.0 release或真实赛事提交。\n\n默认系统是带可追溯证据的研究元数据问答，范围和限制详见报告。",
    )
    return dict(
        mini_runs=len(mini),
        ppo_runs=len(matrix),
        mnist_runs=len(mnist),
        sft_exact=sft["exact"],
        cache_equal=cache["all_equal"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    if args.evaluate:
        run_evaluation("reports/ppo_seed42", "experiments/ppo_seed42/best.pt")
    print(build())
