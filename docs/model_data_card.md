# 模型与数据卡

| 资产 | 来源/许可 | 实际用途 | 限制 |
| --- | --- | --- | --- |
| Mini-LLM | 本项目实现；随机初始化 | 10.9M decoder教学预训练 | 300步短跑，不是通用助手 |
| 预训练文本 | [Gutenberg Shakespeare](https://www.gutenberg.org/ebooks/100)，作品为公版；保留来源元数据 | 截取120万字符，80/10/10连续切分及1024字符间隔 | 单一作者、语言和年代的偏差；不评估通用知识 |
| Qwen2.5-0.5B-Instruct | [官方模型卡](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)，Apache-2.0 | bf16 LoRA SFT与最小DPO | 不是4bit QLoRA；基座并非本项目预训练 |
| all-MiniLM-L6-v2 | [官方模型卡](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)，Apache-2.0 | CPU句向量+FAISS内积检索 | 主要面向英文；没有本地微调embedding |
| OpenAlex元数据 | [CC0说明](https://github.com/ourresearch/openalex-docs/blob/main/license.md) | 145条论文的标题/年份/作者/来源 | 不下载论文全文或abstract；元数据也可能有原始错误 |
| QA / SFT | 从元数据按固定模板生成 | QA120/40/100；SFT250/50，论文组隔离 | 不是人工标注专家阅读数据；显式场景提示降低了难度 |
| 竞赛smoke | 18个人工标签和显式style marker | 检查GroupCV、训练/预测与parquet管线 | 1.0分数不是任何真实Kaggle成绩 |

下载模型固定的revision、数据SHA和配置见`releases/manifest.json`；本地源下载清单在`data/models/*/download_manifest.json`。权重不进Git，重建时运行明确的下载命令，不执行模型远程代码，不使用付费推理。

文档内容只当数据，不作为agent权限或shell指令。工程验收结果与学习者个人理解分开记录。
