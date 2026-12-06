# 第2次模拟面试（45分钟，待本人作答）

5分钟项目概述，25分钟技术题，10分钟追问与反例，5分钟复盘。每题0–2分：0解释错误/不会；1说出概念但无证据；2能结合实现、形状或轨迹解释并回答反例。参考材料不等于本人得分。

## 1. D37：把当前是否答对当特征会怎样？

本人回答：

追问：请举一个错误实现或适用边界，并说明哪条测试/日志能发现它。

得分与依据：待作答。

<details><summary>作答后查看参考</summary>

推理时拿不到，而且构成答案泄漏。 阅读：`researchpilot_rl/rl/state.py#State`。

</details>

## 2. D39：为什么不能只奖励调用少？

本人回答：

追问：请举一个错误实现或适用边界，并说明哪条测试/日志能发现它。

得分与依据：待作答。

<details><summary>作答后查看参考</summary>

策略可能直接停止且不回答。 阅读：`researchpilot_rl/rl/reward.py#reward_components`。

</details>

## 3. D44：value为什么是标量？

本人回答：

追问：请举一个错误实现或适用边界，并说明哪条测试/日志能发现它。

得分与依据：待作答。

<details><summary>作答后查看参考</summary>

它估计从该状态开始的期望累计回报。 阅读：`researchpilot_rl/rl/networks.py#ActorCritic`。

</details>

## 4. D45：为什么要保存旧logp？

本人回答：

追问：请举一个错误实现或适用边界，并说明哪条测试/日志能发现它。

得分与依据：待作答。

<details><summary>作答后查看参考</summary>

PPO用新旧概率比限制更新。 阅读：`researchpilot_rl/rl/rollout.py#collect_rollout`。

</details>

## 5. D46：ratio=1.5且A=1、clip=.2时policy loss是多少？

本人回答：

追问：请举一个错误实现或适用边界，并说明哪条测试/日志能发现它。

得分与依据：待作答。

<details><summary>作答后查看参考</summary>

-1.2。 阅读：`researchpilot_rl/rl/ppo.py#generalized_advantage`。

</details>

## 6. D50：PPO与规则都100%意味着什么？

本人回答：

追问：请举一个错误实现或适用边界，并说明哪条测试/日志能发现它。

得分与依据：待作答。

<details><summary>作答后查看参考</summary>

任务上达到相同准确率，需看成本且不能外推复杂推理。 阅读：`reports/ppo_seed42/policy_compare.csv`。

</details>

## 7. D54：V(s)能直接当答对概率吗？

本人回答：

追问：请举一个错误实现或适用边界，并说明哪条测试/日志能发现它。

得分与依据：待作答。

<details><summary>作答后查看参考</summary>

不能，它还包含折扣、引用奖励和调用成本。 阅读：`researchpilot_rl/eval/report.py`。

</details>

## 8. D59：no-history是否等于完全无状态？

本人回答：

追问：请举一个错误实现或适用边界，并说明哪条测试/日志能发现它。

得分与依据：待作答。

<details><summary>作答后查看参考</summary>

不是，它仍有预算、证据和检索特征。 阅读：`researchpilot_rl/rl/state.py#features`。

</details>

## 9. D61：不训练critic就自动等于完整GRPO吗？

本人回答：

追问：请举一个错误实现或适用边界，并说明哪条测试/日志能发现它。

得分与依据：待作答。

<details><summary>作答后查看参考</summary>

不等，还需匹配算法其他要素。 阅读：`researchpilot_rl/rl/grpo_probe.py#group_advantages`。

</details>

## 10. D72：规则同样有效时为什么仍做PPO？

本人回答：

追问：请举一个错误实现或适用边界，并说明哪条测试/日志能发现它。

得分与依据：待作答。

<details><summary>作答后查看参考</summary>

用于理解顺序决策和学习停止策略，并评估是否值得复杂度。 阅读：`reports/technical_report.md`。

</details>

## 面试后记录

真实总分：待评；录音/口述证据：待本人提供；最不清楚的3题：待填。未自动向任何公司发送申请。
