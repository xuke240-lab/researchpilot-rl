# ResearchPilot-RL 数据流与阅读顺序

```mermaid
flowchart LR
 Q[问题: 字符串] --> S[可见状态: 预算/候选/已读证据/动作历史]
 S --> P[规则或小型 PPO policy]
 P --> T[严格工具执行器]
 T --> R[Search / ReadChunk / Rewrite / Rerank]
 R --> S
 P --> F[Finish 或预算用尽]
 F --> A[从已读元数据抽取答案]
 A --> C[答案 + 引用 + request_id + trace]
 G[训练期标准答案] -.仅用于终局奖励.-> W[分项 reward]
 W -.rollout / GAE / PPO 更新.-> P
```

**训练/推理边界**：policy特征不包含gold answer/evidence_ids；答案函数只看ReadChunk已读文档。在线没有标准答案，不计算正确性奖励。所有动作（含Finish、无效调用）都占预算；最大8次。

三个模型链路相互独立：

1. `mini_llm/`：字节BPE→Embedding→RoPE Causal Attention→RMSNorm/SwiGLU→next-token logits，从随机权重训练10.9M模型。
2. `researchpilot_rl/train/`：公开Qwen 0.5B→LoRA SFT→最小DPO；训练结构化工具输出。此实验不自动代替在线PPO控制器，也不声称开放规划能力。
3. `researchpilot_rl/rl/`：16维观察→64维小型Actor-Critic→5个离散工具动作，PPO只更新这个控制器。

从D03按天阅读，不必一次读全仓库。默认在线回答为研究元数据抽取，支持年份、第一作者、DOI/venue等字段；引号中的论文标题是当前查询接口约定，未覆盖字段或缺证据会拒答。

服务每次请求创建自己的ToolEnv；索引只读共享。工具线程超时不等于强制杀线程，因此工具保持本地只读，禁止把文档当代码执行。TraceStore内存有容量上限，`data/traces/`保留脱敏文件；内存过期或进程重启后的旧trace不会自动载回HTTP接口。
