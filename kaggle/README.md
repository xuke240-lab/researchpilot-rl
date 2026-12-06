# 竞赛基线与真实状态

原计划赛事：[Name That LLM](https://www.kaggle.com/competitions/name-that-llm)。官方规则、截止时间、列名、标签和输出要求均以你实际进入的赛事页面为准。原计划D53日期与其写的截止时间存在先后冲突，不能等到D53才核对。

**已实现**：word/char TF-IDF + LinearSVC，StratifiedGroupKFold（按prompt组），每折单独拟合vectorizer，OOF、混淆矩阵、固定blend候选、保存模型与parquet预测、与sample submission列和顺序核验。

**已运行**：`python -m competition.smoke`，360条、18个人工标签、20个prompt组。输出在`kaggle/smoke/`，显式标记synthetic。合成1.0不代表任何比赛成绩。

**尚未完成的外部事项**：本人登录、接受规则、成功参赛、下载真实数据、按真实schema接入、官方Notebook运行/提交回执。未发现本地真实竞赛train文件；没有读取任何账号密钥，也没有伪造提交或名次。

真实数据准备好后（列名参数按实际修改）：

```powershell
python -m competition.baseline --train data/kaggle/train.csv --text-col response --target-col model --group-col prompt_id --output kaggle/real_run01
```

`competition.baseline.predict`可生成预测；先提供官方sample_path进行格式/ID顺序校验，再由本人实际提交。输入可为CSV或parquet。代码不假设18个真实类别名称，更不会用合成标签替代赛事标签。

OOF候选选择分数存在选择偏差；本项目没有嵌套CV或最终隐藏测试结果，不将最高OOF当无偏性能。
