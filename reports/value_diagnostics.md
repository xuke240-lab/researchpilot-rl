# Value函数诊断

测试100题，共310个决策前状态；γ=.99。V(s)对未来折扣回报的MSE=0.013869，Pearson相关=0.4580。

value不是答对概率，也不是当前一步奖励。固定确定性策略下的实际回报只是一种诊断；训练value估计的是训练时随机策略的期望，两者不必完全一致。

原始状态级记录：[value_diagnostics.jsonl](value_diagnostics.jsonl)。

![value与实际回报](figures/value.png)
