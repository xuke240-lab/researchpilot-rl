# ResearchPilot-RL｜84天教学式理解计划

沿用原84天顺序和目标。助手写代码并提供真实实验；你按天读懂、预测、运行轻量实验、口述和复盘。

代码完成不等于个人已掌握。D01/D02保留既有工程验收，其余学习状态不自动推进。

先运行 `conda activate research-rl`，在项目根目录使用 `python -m teaching.lesson D03 --demo`。

每天提交用自己的话写的解释、预测与实测对照、小改动或反例、未解决问题。详见每日页；参考答案折叠在自测题后。

| Day | 原任务 / 教学页 | 阅读入口 |
| --- | --- | --- |
| D01 | [环境与仓库](days/D01.md) | `src/check_env.py` |
| D02 | [JSONL 和数据校验](days/D02.md) | `src/data/jsonl_io.py#validate_record` |
| D03 | [Tensor 与梯度核对](days/D03.md) | `experiments/gradcheck.py#run` |
| D04 | [MNIST 可复现实验](days/D04.md) | `experiments/train_mnist.py#run` |
| D05 | [训练日志与测试集隔离](days/D05.md) | `src/train/engine.py` |
| D06 | [Checkpoint 和恢复](days/D06.md) | `src/train/checkpoint.py#save_checkpoint` |
| D07 | [周复盘与恢复](days/D07.md) | `reports/week01.md` |
| D08 | [Tokenizer 与 BPE](days/D08.md) | `mini_llm/tokenizer.py#ByteBPE` |
| D09 | [Embedding 与位置](days/D09.md) | `mini_llm/embedding.py#TokenEmbedding` |
| D10 | [手写 Causal Self-Attention](days/D10.md) | `mini_llm/attention.py#CausalAttention` |
| D11 | [RoPE 与 KV Cache 原理](days/D11.md) | `mini_llm/rope.py#apply_rope` |
| D12 | [RMSNorm 与 SwiGLU](days/D12.md) | `mini_llm/layers.py#RMSNorm` |
| D13 | [Decoder Block 集成](days/D13.md) | `mini_llm/model.py#Block` |
| D14 | [周复盘与恢复](days/D14.md) | `reports/week02.md` |
| D15 | [微型预训练数据](days/D15.md) | `mini_llm/data/pretrain.py#prepare` |
| D16 | [训练 loop 与采样](days/D16.md) | `mini_llm/train.py#train` |
| D17 | [Mini-LLM 基线预训练](days/D17.md) | `experiments/pretrain_run01/result.json` |
| D18 | [Greedy 与 Sampling 推理](days/D18.md) | `mini_llm/generate.py#generate` |
| D19 | [KV Cache 与推理速度](days/D19.md) | `mini_llm/inference_cache.py#benchmark` |
| D20 | [实验报告与消融](days/D20.md) | `reports/mini_llm_report.md` |
| D21 | [周复盘与恢复](days/D21.md) | `reports/week03.md` |
| D22 | [ResearchPilot 数据集](days/D22.md) | `researchpilot_rl/scripts/prepare_data.py#prepare` |
| D23 | [BM25 检索器](days/D23.md) | `researchpilot_rl/retrieval/bm25.py#BM25` |
| D24 | [Dense Embedding 检索](days/D24.md) | `researchpilot_rl/retrieval/dense.py#DenseIndex` |
| D25 | [混合召回与 Rerank](days/D25.md) | `researchpilot_rl/retrieval/hybrid.py#HybridIndex` |
| D26 | [证据引用与 QA](days/D26.md) | `researchpilot_rl/agent/answer.py#answer_from_evidence` |
| D27 | [建立固定评测集](days/D27.md) | `researchpilot_rl/eval/run_eval.py#evaluate` |
| D28 | [周复盘与恢复](days/D28.md) | `reports/week04.md` |
| D29 | [LoRA 数学与实现](days/D29.md) | `mini_llm/lora.py#LoRALinear` |
| D30 | [工具调用 SFT 数据](days/D30.md) | `researchpilot_rl/data/tool_sft.jsonl` |
| D31 | [小模型微调试运行](days/D31.md) | `researchpilot_rl/train/sft_smoke.py` |
| D32 | [SFT 训练与保存](days/D32.md) | `researchpilot_rl/train/sft.py#train` |
| D33 | [结构化输出评测](days/D33.md) | `researchpilot_rl/eval/tool_schema.py#score_response` |
| D34 | [DPO 原理与对照](days/D34.md) | `researchpilot_rl/train/dpo_baseline.py#dpo_loss` |
| D35 | [周复盘与恢复](days/D35.md) | `reports/week05.md` |
| D36 | [工具规范与执行器](days/D36.md) | `researchpilot_rl/tools/registry.py#Registry` |
| D37 | [Agent 状态表示](days/D37.md) | `researchpilot_rl/rl/state.py#State` |
| D38 | [顺序决策环境](days/D38.md) | `researchpilot_rl/rl/env.py#ToolEnv` |
| D39 | [奖励函数 V1](days/D39.md) | `researchpilot_rl/rl/reward.py#reward_components` |
| D40 | [随机与规则策略](days/D40.md) | `researchpilot_rl/rl/baselines.py#Baseline` |
| D41 | [轨迹日志与可回放](days/D41.md) | `researchpilot_rl/rl/trace.py#replay` |
| D42 | [周复盘与恢复](days/D42.md) | `reports/week06.md` |
| D43 | [赛事报名核查与固定划分](days/D43.md) | `competition/baseline.py#train` |
| D44 | [PPO Actor-Critic 基础](days/D44.md) | `researchpilot_rl/rl/networks.py#ActorCritic` |
| D45 | [Rollout 采集](days/D45.md) | `researchpilot_rl/rl/rollout.py#collect_rollout` |
| D46 | [GAE 与 PPO clipped loss](days/D46.md) | `researchpilot_rl/rl/ppo.py#generalized_advantage` |
| D47 | [PPO 小规模训练](days/D47.md) | `researchpilot_rl/rl/train.py#train` |
| D48 | [竞赛大复盘](days/D48.md) | `kaggle/final_candidates.md` |
| D49 | [周复盘与恢复](days/D49.md) | `reports/week07.md` |
| D50 | [PPO vs 规则策略](days/D50.md) | `reports/ppo_seed42/policy_compare.csv` |
| D51 | [Reward 消融 A](days/D51.md) | `experiments/ablation_cost/result.json` |
| D52 | [Reward 消融 B](days/D52.md) | `experiments/ablation_grounding/result.json` |
| D53 | [竞赛最终提交](days/D53.md) | `kaggle/submission_log.md` |
| D54 | [Value 函数诊断](days/D54.md) | `researchpilot_rl/eval/report.py` |
| D55 | [轨迹质量分析](days/D55.md) | `reports/trajectory_analysis.md` |
| D56 | [周复盘与恢复](days/D56.md) | `reports/week08.md` |
| D57 | [离线评测集扩容](days/D57.md) | `researchpilot_rl/eval/benchmark.jsonl` |
| D58 | [检索提升实验](days/D58.md) | `reports/retrieval_ablation.md` |
| D59 | [策略结构改进](days/D59.md) | `researchpilot_rl/rl/state.py#features` |
| D60 | [奖励归一化与探索](days/D60.md) | `experiments/run_rl_matrix.py` |
| D61 | [GRPO 对照（可选）](days/D61.md) | `researchpilot_rl/rl/grpo_probe.py#group_advantages` |
| D62 | [统计稳定性](days/D62.md) | `reports/stability_v1.md` |
| D63 | [周复盘与恢复](days/D63.md) | `reports/week09.md` |
| D64 | [服务 API](days/D64.md) | `researchpilot_rl/server/app.py#create_app` |
| D65 | [检索索引持久化](days/D65.md) | `researchpilot_rl/scripts/build_index.py` |
| D66 | [运行日志与追踪](days/D66.md) | `researchpilot_rl/observability/traces.py#TraceStore` |
| D67 | [工程评测脚本](days/D67.md) | `researchpilot_rl/eval/report.py` |
| D68 | [服务可靠性](days/D68.md) | `researchpilot_rl/tests/test_server.py` |
| D69 | [端到端演示](days/D69.md) | `demo/app.py#ask` |
| D70 | [周复盘与恢复](days/D70.md) | `reports/week10.md` |
| D71 | [核心 README](days/D71.md) | `README.md` |
| D72 | [技术报告](days/D72.md) | `reports/technical_report.md` |
| D73 | [项目架构图](days/D73.md) | `docs/architecture.md` |
| D74 | [训练问题排障总结](days/D74.md) | `docs/debug_playbook.md` |
| D75 | [简历项目改写](days/D75.md) | `resume/project_bullets.md` |
| D76 | [模拟技术面试](days/D76.md) | `reports/mock_interview01.md` |
| D77 | [周复盘与恢复](days/D77.md) | `reports/week11.md` |
| D78 | [最终固定评测](days/D78.md) | `releases/v1_eval.csv` |
| D79 | [种子复现](days/D79.md) | `reports/final_stability.md` |
| D80 | [部署打包](days/D80.md) | `Dockerfile` |
| D81 | [综合报告](days/D81.md) | `reports/final_portfolio.md` |
| D82 | [第二次模拟面试](days/D82.md) | `reports/mock_interview02.md` |
| D83 | [发布项目与成果](days/D83.md) | `portfolio.md` |
| D84 | [最终复盘与下一轮计划](days/D84.md) | `reports/week12.md` |
