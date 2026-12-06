# 排障记录与预案

## 本次真实发现：不同ID、相同标题

最初按OpenAlex work ID去重和分组，测试发现300条SFT只有296条不同prompt。追踪后发现同标题有多个ID/版本。这不只导致重复，还可能让同一事实以不同ID落入训练/验证，年份或作者标签也可能产生歧义。

修复：先对标题分词、规范化去重，再固定seed按论文组切分。语料由150条变成145条；重建QA/SFT/索引，重训并重评所有受影响PPO/SFT/DPO。回归测试同时检查规范化标题唯一、QA组间隔离、SFT prompt唯一。检查点记录QA hash，旧数据训练的模型在加载时会拒绝。

验证：`python -m pytest researchpilot_rl/tests/test_rl.py -k split -q`。这是实际事故；下列条目是预防指南，不冒充本次亲历。

## NaN预案

从输入是否有限、形状广播、loss定义、mask完全不可见、log-softmax数值与梯度开始。先用小batch/float64对照；再考虑学习率、bf16和梯度裁剪。不要把所有NaN都归因于学习率。全padding attention需避免softmax(-inf,...,-inf)传播NaN。

## OOM预案

先减少batch/上下文，使用梯度累积和gradient checkpointing；观测实际峰值。LoRA减少训练参数，不会消除基座前向的激活开销。未实际运行4bit路径，所以不报告QLoRA显存结果。

## 梯度错误

用D03的手算/autograd/有限差分三路核验。LoRA初始化B=0使A第一步梯度可能为0，属于正确数学结果。验证只冻结基座、未误冻adapter；检查zero_grad位置和累积loss除数。

## 续训不一致

只恢复model不够，还要optimizer、数据采样器/RNG、配置、训练步数。`tests/test_checkpoint.py`比较连续与中断两条路径的loss、参数，要求完全一致。当前测试覆盖CPU小模型；不承诺所有GPU kernel逐bit确定。

## 分数异常高

检查重复标题、同prompt跨折、测试答案进入特征、全数据拟合vectorizer，以及问题模板是否过于简单。当前书目QA规则已满分，不能把PPO满分解释为开放研究agent突破。
