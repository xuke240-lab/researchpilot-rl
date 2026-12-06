# Mini-LLM 实测报告

| name | parameters | context | heads | steps | val_loss | peak_MiB | tokens_per_second |
| --- | --- | --- | --- | --- | --- | --- | --- |
| mini_seed42 | 10916736 | 128 | 6 | 300 | 3.2470 | 320.5840 | 15492.7014 |
| mini_seed43 | 10916736 | 128 | 6 | 300 | 3.2526 | 320.5840 | 14664.9378 |
| mini_seed44 | 10916736 | 128 | 6 | 300 | 3.2405 | 320.5840 | 15922.5886 |
| mini_heads3 | 10916736 | 128 | 3 | 300 | 3.2057 | 301.2422 | 15342.9354 |
| mini_context64 | 10916736 | 64 | 6 | 600 | 3.0682 | 223.7676 | 6826.0960 |

语料：Project Gutenberg Shakespeare，SHA与分割见本地data/pretrain/manifest.json。BPE只拟合训练文本；验证与测试隔离。每个变体训练307200个token；context64需要600步，context128为300步。较短context的验证采样和任务难度不同，loss差不能直接解释为模型更强；吞吐含评测/保存开销，属于端到端训练速度。

3个seed验证loss均值=3.24669，样本标准差=0.00605。

KV Cache：5个prompt贪心输出全部一致=True；真实延迟和生成样本见[cache_benchmark.json](cache_benchmark.json)。本次只作短程教学预训练，不宣称通用语言能力。

![验证曲线](figures/mini_loss.png)
