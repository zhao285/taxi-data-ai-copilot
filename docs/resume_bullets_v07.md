# v0.7 简历 bullet / 1 分钟自我介绍 / 投递速查

> 所有数字来自本仓库 v0.7 记录；项目是**个人项目 + 5,000 条模拟订单**。面试时主动说清边界，比把数字写大更加分。

## 1. 简历版（4 条，AI 应用 / Agent 方向）

- **独立设计网约车运营数据分析 Agent**：LangGraph + DeepSeek Tool Calling，串联指标卡检索、Hybrid SOP RAG（BGE + char TF-IDF → RRF → feature rerank）、只读 SQL 安全校验、数字 grounded 核验、多轮记忆与 SSE 流式接口；50 条自建 case / 54 个 run 自动初筛 50/50（Wilson 95% CI 92.9%–100%），平均 2.91 次工具调用 / 6.45 秒。
- **用评测驱动修真实问题**：从 39/50 基线出发，按失败类型修复日期/区间/派生数字的 grounded 误报、复杂题最后一步强制收尾、因果题强制查数；新增 hybrid 检索评测（12 文档级 + 18 chunk 级），chunk Top-1 从 17/18 提升到 18/18、MRR 0.963→1.000；对比 BGE cross-encoder 未超过 feature rerank 后不将其设为默认。
- **把统计严谨性和引用核验做进产品**：为取消率加 Wilson 95% CI、为 What-if 加 1000 次 bootstrap（“少取消 4 单”的 95% 区间 0–11 单），异常雷达 54 个细分注明未做多重比较校正；实现句级 claim 审计与受校验的引用修复 pass，将未标引用建议句 17/34 降至 1/31，数字 claim 78/78 有据。
- **工程交付**：FastAPI v0.7 契约（`claim_audit` / `citation_repair` / hybrid 元数据）、`/ready` 就绪探针、离线 `smoke_check.py` 20/20、CI、**102 个 pytest**；Docker Compose v0.7 重建后 api/ui 均 healthy、容器内 smoke 20/20；提供故障矩阵与回滚清单。

### 精简版（3 条，投递空间有限时）

- **Agent + RAG**：LangGraph + Tool Calling 运营分析 Agent；Hybrid SOP RAG（BGE/FAISS + TF-IDF → RRF → rerank）使 chunk Top-1 17/18→18/18；只读 SQL 安全校验 + grounded 核验 + 多轮记忆 + SSE。
- **评测 + 统计**：自建 50-case / 54-run 轨迹评测，修 grounded 误报等问题后自动初筛 50/50（Wilson CI 92.9%–100%）；落 Wilson 区间、What-if bootstrap、句级 claim 审计（未标引用建议句 17/34→1/31）。
- **工程**：FastAPI v0.7 + OpenAPI + `/ready` + smoke 20/20 + CI；102 个 pytest；Docker Compose v0.7 重建实测 api/ui healthy。

## 2. 1 分钟自我介绍（口播，约 300–350 字）

> 我是东北农业大学数据科学与大数据技术 2027 届本科生，方向是 AI 应用和 Agent 开发。我独立做了一个网约车运营数据分析工作台：用户用中文提问，Agent 会先检索指标口径和运营 SOP，再决定调用只读 SQL，最后给出带数字核验和引用的回答。  
> 我最想讲的是“怎么证明它可信”：我写了 50 条评测 case，从 39/50 修 grounded 误报、收尾和取数策略到 50/50；但我会说这不是 100% 准确率，Wilson 区间是 92.9%–100%。我又做了 hybrid RAG，在自己的 chunk 级回归集上把 Top-1 从 17/18 提到 18/18，但 cross-encoder 没赢，所以没有硬上。产品里给取消率加了置信区间和 What-if bootstrap，也做了句级引用审计，把未标引用建议句从 17/34 降到 1/31。  
> 工程上补齐了 API 契约、`/ready`、CI 和 102 个测试，Docker 也重建验证过。全部数据是模拟的，是个作品集项目，不是生产系统，但我尽量把每条结论都做成可追溯、可复现、带边界的。

## 3. 30 秒电梯版

> 我做了一个把中文运营问题转成可追溯 SQL 的 AI 数据分析工作台：LangGraph Agent + Hybrid RAG + 只读 SQL 安全校验 + 数字核验。我用 50-case 评测驱动修 bug，用 Wilson/bootstrap 表达不确定性，用句级 claim 审计抓漏引用；现在 102 个测试、Docker 实测 healthy。全部是模拟数据的个人项目，我把“哪里能信、哪里不能信”讲清楚。

## 4. 按岗位调整侧重点

| 岗位 | 先讲什么 | 关键词 |
|---|---|---|
| AI 应用 / Agent 开发 | LangGraph 工作流、工具调用、RAG、引用修复、失败处理 | 状态机 / Tool Calling / Hybrid RAG / 可追溯 |
| AI 评测 / 数据质量 | 50-case 失败分类、39→50 的修复、Wilson CI、claim 审计 | 评测驱动 / 失败类型 / 校准 / 边界 |
| 数据运营 / 数据分析 | 指标口径、SOP、取消率诊断、What-if、统计不确定性 | 口径 / 漏斗与基准 / Wilson / bootstrap |
| 后端 / 工程 | FastAPI 契约、`/ready`、smoke、CI、Docker | API 契约 / 可观测性 / 发布清单 |

## 5. 投递前红线

- 写“自动初筛 50/50”，不要写“准确率 100%”；50 条是作者自建、单次运行。
- Hybrid 的 18/18 要带上下文：“在 12 文档级 + 18 chunk 级同源回归集上，权重在该集校准”。
- 不要写“引用全部被证明”；说“句级启发式审计 + 弱引用 8 条待语义/人工抽检”。
- What-if 写“静态情景 / bootstrap 区间”，不要写“预计收益/保证省成本”。
- Docker 只写“单机 Compose 验证”，不要写“生产高可用”；无鉴权/限流/HA。
- 项目是**个人项目 + 模拟数据**，简历上保留这个限定。

## 6. 相关证据

- [v0.7 面试讲解稿](interview_project_story_v07.md)
- [50-case 评测报告](eval_agent_report_v07.md)、[迭代记录](eval_agent_v07_iteration.md)
- [统计严谨性](v0.7_statistics.md)
- [RAG 与 Claim 核验](v0.7_rag_claim_audit.md)、[检索评测](eval_rag_report_v07.md)、[claim 审计](eval_claim_audit_report_v07.md)
- [工程可靠性与交付](v0.7_engineering_delivery.md)、[OpenAPI v0.7](openapi_v0.7.json)
