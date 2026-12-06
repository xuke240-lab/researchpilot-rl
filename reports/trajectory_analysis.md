# 轨迹质量分析

| policy | calls | count | success |
| --- | --- | --- | --- |
| random | 1–2 | 55 | 0.1091 |
| random | 3–5 | 17 | 0.3529 |
| random | 6–8 | 28 | 0.8214 |
| fixed | 1–2 | 0 | N/A |
| fixed | 3–5 | 100 | 1.0000 |
| fixed | 6–8 | 0 | N/A |
| heuristic | 1–2 | 0 | N/A |
| heuristic | 3–5 | 100 | 1.0000 |
| heuristic | 6–8 | 0 | N/A |
| ppo | 1–2 | 0 | N/A |
| ppo | 3–5 | 100 | 1.0000 |
| ppo | 6–8 | 0 | N/A |

下列是random基线的真实失败，不冒充PPO失败。PPO在当前100题的失败数为0；这反映任务较简单，不代表开放场景零失败。

## test-000-year

问题：What is the publication year of "Decoupled Weight Decay Regularization"?

轨迹：Finish

实际：`INSUFFICIENT_EVIDENCE`；期望：`2017`。

调用数=1；读取的引用数=0。优先检查是否在读全证据前停止、读错候选或反复调用耗尽预算。完整观察与分项奖励见原始trace。

## test-001-year

问题：What is the publication year of "MapReduce: simplified data processing on large clusters"?

轨迹：Finish

实际：`INSUFFICIENT_EVIDENCE`；期望：`2008`。

调用数=1；读取的引用数=0。优先检查是否在读全证据前停止、读错候选或反复调用耗尽预算。完整观察与分项奖励见原始trace。

## test-002-year

问题：What is the publication year of "Scikit-learn: Machine Learning in Python"?

轨迹：Finish

实际：`INSUFFICIENT_EVIDENCE`；期望：`2012`。

调用数=1；读取的引用数=0。优先检查是否在读全证据前停止、读错候选或反复调用耗尽预算。完整观察与分项奖励见原始trace。

## test-002-author

问题：Identify the lead researcher for "Scikit-learn: Machine Learning in Python".

轨迹：Search → Finish

实际：`INSUFFICIENT_EVIDENCE`；期望：`Fabián Pedregosa`。

调用数=2；读取的引用数=0。优先检查是否在读全证据前停止、读错候选或反复调用耗尽预算。完整观察与分项奖励见原始trace。

## test-003-year

问题：What is the publication year of "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks"?

轨迹：Search → Finish

实际：`INSUFFICIENT_EVIDENCE`；期望：`2020`。

调用数=2；读取的引用数=0。优先检查是否在读全证据前停止、读错候选或反复调用耗尽预算。完整观察与分项奖励见原始trace。
