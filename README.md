# ResearchPilot-RL：84天教学式项目

由助手实现代码并运行实验，你沿原84天计划逐日**读懂→预测→运行→解释→迁移**。不是每天从空文件重写，也不把助手跑通当成你已经掌握。

**从这里开始：[84天总目录](teaching/README.md) · [D03理解页](teaching/days/D03.md) · [提交模板](teaching/submissions/D03.md)**

每天都有“我写了什么、阅读顺序、核心讲解、小实验、两道自测及折叠答案、本人理解提交”。保留原计划顺序、主题、234小时和并行事项，不自动重排日期。D01/D02原代码保留。

## 先运行今天的轻量教学

在项目根目录，使用你已有的Conda环境：

```powershell
conda activate research-rl
python -m teaching.lesson D03 --demo
python -m pytest -q
```

Conda管理环境，Python执行代码，两者不互斥。`--demo`运行轻量示例或读取真实报告，不自动启动全量训练。

## 实现与真实验证

| 模块 | 代码范围 | 验证 |
| --- | --- | --- |
| 训练工程 | MNIST、日志、配置、RNG检查点恢复 | 3seed训练、精确恢复测试 |
| 手写Mini-LLM | Byte BPE、Embedding、Attention、RoPE、RMSNorm、SwiGLU、采样、KV Cache、LoRA | 10.9M参数真实短程预训练，3seed/head/context/cache对照 |
| 研究检索 | BM25、MiniLM/FAISS、RRF、rerank、引用/拒答 | 145条CC0研究元数据，120/40/100论文组隔离QA |
| 微调 | 公开Qwen0.5B LoRA SFT、参考策略DPO | SFT80步/50条生成评测；DPO20步 |
| 工具RL | 5工具、预算8、状态/奖励/轨迹、Actor-Critic、GAE/PPO | 3seed、奖励/历史/预算embedding对照 |
| 服务 | FastAPI、索引、脱敏trace、CLI、故障测试 | `/health /ask /trace /eval` |
| 竞赛 | 按prompt分组CV、word/char TF-IDF、LinearSVC、parquet | 只有18人工标签的合成smoke，无真实比赛成绩 |

默认在线答案是**元数据抽取**，不覆盖论文全文理解。PPO更新小型工具控制器，未更新整个LLM；SFT是独立格式适配实验链路。[架构](docs/architecture.md) · [模型/数据卡](docs/model_data_card.md)。

100条受限QA上PPO与heuristic均100%正确，平均调用3.10 vs 3.20；没有准确率提升，不外推开放agent。50条模板工具场景中LoRA完全匹配96%，基座26%。Mini-LLM验证loss约3.24，只是短程教学训练。[技术报告](reports/technical_report.md) · [Mini-LLM报告](reports/mini_llm_report.md) · [综合成果](reports/final_portfolio.md) · [实际验证记录](reports/validation.json)。

## 演示与安装

```powershell
python -m demo.app
python -m researchpilot_rl.server.app
```

打开http://127.0.0.1:8000/docs。查询用引号包住论文标题；从`researchpilot_rl/data/corpus.jsonl`选存在的标题，缺证据则返回`INSUFFICIENT_EVIDENCE`。默认BM25+heuristic+抽取答案，无LLM付费API调用。

已有PyTorch环境：`python -m pip install -e ".[llm,test]"`。新环境和Docker见[部署说明](docs/deploy.md)。`requirements-dev.lock`为本机快照；下方原D01依赖记录保留作历史，不代表所有平台均已重建。

显式下载公开模型并建索引：

```powershell
python -m researchpilot_rl.scripts.fetch_models
python -m researchpilot_rl.scripts.fetch_models --model sentence-transformers/all-MiniLM-L6-v2 --output data/models/minilm
python -m researchpilot_rl.scripts.build_index --dense
```

下载锁定revision，不执行远程模型代码，不上传。QA/corpus随源码提供；`prepare_data`缓存缺失时才联网更新元数据，数据变更后要重建索引和重训/评测。

## 复现实验

以下命令实际训练，学习时优先用每日轻量入口。权重与原始下载不进Git，新checkout需复训或恢复可信备份。

```powershell
python -m experiments.gradcheck
python -m experiments.train_mnist --output experiments/mnist_run01
python -m mini_llm.data.pretrain
python -m mini_llm.train
python -m mini_llm.inference_cache
python -m researchpilot_rl.train.sft_smoke
python -m researchpilot_rl.train.sft
python -m researchpilot_rl.eval.tool_schema --adapter experiments/sft_run01/adapter --output reports/tool_schema_sft
python -m researchpilot_rl.train.dpo_baseline
python -m researchpilot_rl.rl.train
python -m experiments.run_rl_matrix
python -m experiments.run_state_extensions
python -m experiments.run_neural_matrix
python -m researchpilot_rl.eval.report
```

报告汇总依赖完整实验产物；缺失会失败，不编造数据。单独100题评测：`python -m researchpilot_rl.eval.run_eval --checkpoint experiments/ppo_seed42/best.pt`；不加载检查点评测规则：`python -m researchpilot_rl.eval.run_eval`。

服务加载PPO需设置`RP_POLICY_CHECKPOINT=experiments/ppo_seed42/best.pt`，请求中指定`policy="ppo"`。竞赛代码与外部待办见[kaggle说明](kaggle/README.md)。报名、官方提交、求职投递、个人面试作答与公开release均不从代码生成推断完成。

## 每天如何提交理解

填写原Notion学习日志或`teaching/submissions/Dxx.md`：关键函数/版本、自己的3–5句解释、运行前预测、命令与结果、差异原因、概念题作答、一个小改动/反例、未理解位置。

0未读 / 1读过但解释不清 / 2能复现且解释主要步骤 / 3能预测改动并说明边界。助手不代填个人理解分，也不把复制参考答案视为独立掌握。

---

## 下方为D01原始历史记录

项目用途：ResearchPilot-RL 84 天学习工程，D01 完成线性回归训练。
使用环境：Conda 的 research-rl，Python 3.11。

## D01 运行方法

在项目根目录运行，使用已有 Conda 环境：

```powershell
conda activate research-rl
python -m src.check_env
python -m src.train_linear
python -m pytest -q
```

环境检查应显示 Tensor shape 为 `[2, 2]`，mean 为 `2.5`。

## D01 实验与验收记录

- 数据：`x = [[1], [2], [3], [4]]`，`y = 3*x + 2`。
- 参数初值：`w = 0`，`b = 0`；优化器：SGD；损失：均方误差。
- 当前学习率：`0.01`，训练步数：`1000`。
- 最终参数：`w = 3.014892578125`，`b = 1.9562135934829712`。
- 最后一次参数更新后重新计算的 MSE：`0.0003202091611456126`。
- `pytest`：`1 passed`。当前测试验证自动求导，不覆盖训练收敛。
- 原学习率 `1e-4` 在1000步后：`loss=3.7151`、`w=2.6698`、`b=0.9369`；调整后误差明显下降。

## 环境记录

`env_report.md` 保存 Python、PyTorch、CUDA 和 Tensor 检查结果；
`requirements.lock` 保存本次已安装的依赖版本，使用 UTF-8 编码。

当前使用 Python 3.11.18、PyTorch 2.15.0+cu132、RTX 3060 Laptop GPU。
训练示例的张量运行在 CPU 上，CUDA 可用性检查与训练设备是两件事。

新电脑配置时，先创建 Python 3.11 的 Conda 环境，并按
[PyTorch 官方安装页面](https://pytorch.org/get-started/locally/)选择适配系统和显卡的安装方式。
当前依赖清单中的 `+cu132` 表示 GPU 专用构建，可能需要匹配的官方安装源；
本次尚未在全新环境执行完整重建，依赖清单不代表已验证跨电脑安装。
