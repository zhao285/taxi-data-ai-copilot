# v0.7 SOP 检索评测：Dense / Lexical / Hybrid / Rerank

- 运行时间：2026-12-30T00:48:28
- 索引：18 chunks / 5 SOP 文档；embedding `BAAI/bge-small-zh-v1.5`；reranker `BAAI/bge-reranker-v2-m3-int8` cached=True
- **作者自建的同源回归集，不是独立 benchmark；文档和查询同出自一人。**
- 文档级：原 v0.6 的 12 条查询，可接受文档集合；Chunk 级：18 条新查询，每条只接受一个具体 SOP 小节。
- Top-3 = Recall@3（可接受项是否在前 3）；MRR 取首个可接受项排名倒数。

## 结果

| 检索方式 | 文档级 Top-1 | 文档级 Top-3 / Recall@3 | 文档级 MRR | Chunk 级 Top-1 | Chunk 级 Top-3 / Recall@3 | Chunk 级 MRR |
|---|---:|---:|---:|---:|---:|---:|
| BGE dense | 12/12 | 12/12 | 1.0000 | 17/18 | 18/18 | 0.9630 |
| char TF-IDF | 6/12 | 12/12 | 0.7222 | 17/18 | 18/18 | 0.9722 |
| Hybrid (RRF + feature rerank) | 12/12 | 12/12 | 1.0000 | 18/18 | 18/18 | 1.0000 |
| Hybrid + BGE reranker v2-m3-int8 (cross-encoder) | 9/12 | 12/12 | 0.8750 | 17/18 | 18/18 | 0.9722 |

> 说明：`hybrid` = BGE dense + char TF-IDF 两路召回，RRF(k=60) 融合后接 feature rerank（0.70 dense 归一化 + 0.05 lexical 归一化 + 0.20 query-bigram 覆盖率 + 0.05 标题/小节覆盖率；权重在这 30 条同源回归集上校准，不是独立验证）。`hybrid_rerank` = 同一路混合召回后接 BGE cross-encoder v2-m3-int8 精排（若模型未缓存则回退 feature rerank，实际后端见 JSON）。

**本轮结论**：在 chunk 级，hybrid 把 Top-1 从 dense 的 17/18 提到 **18/18**、MRR 从 0.963 提到 **1.000**，同时文档级保持 12/12、MRR 1.0；cross-encoder 在这 30 条同源短查询上没有超过 feature rerank（doc 9/12、chunk 17/18），所以默认 `auto` 选择 **hybrid + feature rerank**，cross-encoder 保留为可选实验，不强行当默认。

## Chunk 级未命中（hybrid_rerank 前 3）

| ID | 查询 | 期望 chunk | 实际前 3 |
|---|---|---|---|
| R16 | 取消订单的price和duration是空值吗？写SQL有什么限制？ | 05_数据边界与回答规范__02 | 03_收入与客单价__01, 05_数据边界与回答规范__02, 01_取消率诊断__04 |

## 读法与边界

- 这是一次检索层对比，不涉及 LLM 回答质量；chunk 级样本只有 18 条，MRR 差异只能作为下一轮调参线索，不能外推。
- 向量检索依赖本地缓存的 BGE 模型；reranker 是可选增强，模型未缓存时只用 feature rerank，不会在请求路径触发大模型下载。
- 追加到 prompt 的 SOP 仍只是分析流程与口径，不是数据结果；数据事实必须来自 run_sql。
- 真实用户口语、领域漂移、更多 SOP 文档上的表现，仍需要扩展独立评测集。

完整逐条结果与每个候选的 dense/lexical/RRF/rerank 分数见 `docs/eval_rag_v07.json`。
