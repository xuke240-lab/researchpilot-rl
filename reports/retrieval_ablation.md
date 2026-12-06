# 检索与证据覆盖对照

| retriever | answerable_questions | recall_at_5 |
| --- | --- | --- |
| BM25 | 90 | 1.0000 |
| MiniLM+FAISS | 90 | 0.9889 |
| Hybrid RRF | 90 | 1.0000 |

固定100题中，无答案题不进入Recall@5分母。策略运行后的evidence recall=1.0000，答案EM=1.0000。这与静态top5召回是不同量。

标题明确的元数据题偏向词面检索，不能据此断言embedding在开放问答中无用。规则与策略可重写查询、重排并选择读取；当前任务未观察到需要复杂条件化检索才能成功的证据。
