# 第1次模拟面试（45分钟，待本人作答）

5分钟项目概述，25分钟技术题，10分钟追问与反例，5分钟复盘。每题0–2分：0解释错误/不会；1说出概念但无证据；2能结合实现、形状或轨迹解释并回答反例。参考材料不等于本人得分。

## 1. D03：为什么除以8而不是4？

本人回答：

追问：请举一个错误实现或适用边界，并说明哪条测试/日志能发现它。

得分与依据：待作答。

<details><summary>作答后查看参考</summary>

mean 对4×2个输出求平均。 阅读：`experiments/gradcheck.py#run`。

</details>

## 2. D06：只存seed够不够？

本人回答：

追问：请举一个错误实现或适用边界，并说明哪条测试/日志能发现它。

得分与依据：待作答。

<details><summary>作答后查看参考</summary>

不够，恢复时需要当时的RNG状态。 阅读：`src/train/checkpoint.py#save_checkpoint`。

</details>

## 3. D10：为什么除sqrt(D)？

本人回答：

追问：请举一个错误实现或适用边界，并说明哪条测试/日志能发现它。

得分与依据：待作答。

<details><summary>作答后查看参考</summary>

控制点积尺度，减轻softmax饱和。 阅读：`mini_llm/attention.py#CausalAttention`。

</details>

## 4. D19：cache节省的是哪些重复计算？

本人回答：

追问：请举一个错误实现或适用边界，并说明哪条测试/日志能发现它。

得分与依据：待作答。

<details><summary>作答后查看参考</summary>

历史token的K/V投影及相关前向计算。 阅读：`mini_llm/inference_cache.py#benchmark`。

</details>

## 5. D25：RRF为什么不直接使用原始分数？

本人回答：

追问：请举一个错误实现或适用边界，并说明哪条测试/日志能发现它。

得分与依据：待作答。

<details><summary>作答后查看参考</summary>

不同检索器分数往往不可比较。 阅读：`researchpilot_rl/retrieval/hybrid.py#HybridIndex`。

</details>

## 6. D29：为什么先把B设为零？

本人回答：

追问：请举一个错误实现或适用边界，并说明哪条测试/日志能发现它。

得分与依据：待作答。

<details><summary>作答后查看参考</summary>

让插入LoRA时等价于原模型。 阅读：`mini_llm/lora.py#LoRALinear`。

</details>

## 7. D34：DPO是否需要训练value网络？

本人回答：

追问：请举一个错误实现或适用边界，并说明哪条测试/日志能发现它。

得分与依据：待作答。

<details><summary>作答后查看参考</summary>

这个目标不需要。 阅读：`researchpilot_rl/train/dpo_baseline.py#dpo_loss`。

</details>

## 8. D38：搜索和阅读能合成一个免费动作吗？

本人回答：

追问：请举一个错误实现或适用边界，并说明哪条测试/日志能发现它。

得分与依据：待作答。

<details><summary>作答后查看参考</summary>

本计划不允许，它们分别消耗一次调用。 阅读：`researchpilot_rl/rl/env.py#ToolEnv`。

</details>

## 9. D46：ratio=1.5且A=1、clip=.2时policy loss是多少？

本人回答：

追问：请举一个错误实现或适用边界，并说明哪条测试/日志能发现它。

得分与依据：待作答。

<details><summary>作答后查看参考</summary>

-1.2。 阅读：`researchpilot_rl/rl/ppo.py#generalized_advantage`。

</details>

## 10. D64：为什么budget=9直接拒绝？

本人回答：

追问：请举一个错误实现或适用边界，并说明哪条测试/日志能发现它。

得分与依据：待作答。

<details><summary>作答后查看参考</summary>

本任务约束最多8次工具调用。 阅读：`researchpilot_rl/server/app.py#create_app`。

</details>

## 面试后记录

真实总分：待评；录音/口述证据：待本人提供；最不清楚的3题：待填。未自动向任何公司发送申请。
