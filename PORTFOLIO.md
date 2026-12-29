# 赵健伯｜AI 应用 / Agent 开发 · AI 产品作品集

东北农业大学（211）· 数据科学与大数据技术 · 2027 届本科  
意向：AI 应用开发 / Agent 开发 / AI 产品 / AI 评测实习（广州 / 深圳，可立即到岗）  
更新：2026-12-30（v0.7 最新版 · Agent 开发 / AI 产品双方向）

> **30 秒概览**：独立完成一个面向网约车运营的 AI 数据分析 Agent 产品——把口语化问题转成只读 SQL，能多轮追问、给出带依据的结论，并用自建评测和 pytest 做回归。既是可测试、可部署的 Agent 系统（LangGraph + Hybrid RAG + 102 tests + Docker），也完整走过 0→1 产品过程（PRD、42 题场景库、6 视图、用户预试、应用内匿名测评、评测驱动迭代）；全部使用模拟数据，是个人项目，不是公司上线产品。

## 两个岗位方向，分别看什么

| 方向 | 这个项目最能证明什么 | 先看证据 |
|---|---|---|
| **开发 / Agent** | 能独立把 Agent 做成可测试、可部署的系统：LangGraph + Tool Calling、Hybrid RAG、claim 审计、API 契约、`/ready`、102 个 pytest、Docker v0.7 healthy | [评测](docs/eval_agent_report_v07.md)、[RAG](docs/v0.7_rag_claim_audit.md)、[工程](docs/v0.7_engineering_delivery.md) |
| **AI 产品** | 从“不会 SQL、怕黑盒”定义 0→1 产品；42 题场景库、6 视图工作台、用户预试→应用内匿名测评、badcase/检索评测驱动迭代 | [工作台说明](docs/v0.7_workbench_release_notes.md)、[用户测评](docs/user_test_inapp_v0.7.md)、[评测迭代](docs/eval_agent_v07_iteration.md) |

**共同加分项：AI 评测 / 统计严谨性**——50-case 自动初筛、Hybrid 检索评测、claim 审计、Wilson 区间与 What-if bootstrap，开发/产品两个方向都可讲；[统计严谨性](docs/v0.7_statistics.md)、[问题库](docs/question_library.md)。

## 项目成果

| 维度 | 结果 |
|---|---|
| Agent 轨迹评测 | v0.7 自建 **50 个 case / 54 个 run、6 类**（精确查数 / 分组对比 / 多步诊断 / 边界澄清 / 安全隐私 / 多轮记忆）；自动初筛 **50/50** 通过；有数据 run grounded 1.0；平均 3.98 步、2.91 次工具调用、6.45 s；作者自建，不是独立 benchmark |
| SOP 检索评测 | 12 条文档级 + 18 条 chunk 级作者同源查询：BGE dense chunk Top-1 17/18；**Hybrid（RRF + feature rerank）chunk 18/18、MRR 1.0，文档 12/12**；BGE cross-encoder 对比 17/18、doc 9/12，未超过 hybrid，不默认 |
| 测试与 CI | **102 个 pytest** 用例通过；GitHub Actions 自动运行 pytest + 离线 `smoke_check.py`（data/index、/health、/ready、检索、OpenAPI 契约） |
| 工程可靠性 | API v0.7.0 契约对齐（claim_audit/citation_repair/hybrid 元数据）、`/ready` 就绪探针（SQLite 5000 行 + 18 SOP chunks）、Docker v0.7 重建后 api/ui 均 healthy + 容器内 smoke 20/20、离线冒烟 20/20、真实 uvicorn 200 + 一轮真实 API E2E、故障矩阵/回滚清单、OpenAPI v0.7 |
| 接口与工具 | FastAPI + SSE、MCP server 3 个工具；Docker Compose v0.7 重建实测 api/ui healthy + 容器内 smoke 20/20 |
| 用户预试 | 2 位匿名参与者、24 条任务记录（P1 12 条 + Q1 12 条）；发现“过度澄清”“该答未答”2 类问题并修改提示词与规则 |
| 交互产品化 | 8 个场景 / **42 个问题**的问题库（含边界与安全题）、随机来一题、回答后 3 个动态追问；6 个视图工作台（总览 / 对话 / 简报 / What-if / 对比 / 评测中心） |
| 分析与决策 | 近 7 天 KPI 与异常雷达、自动图表、一键简报、静态 What-if 试算；默认机场 18–23 点特惠车基线 17.11% 取消率（13/76 单，Wilson 95% CI 10.28%–27.10%） |
| 统计与不确定性 | 取消率 Wilson 95% CI（总览/风险卡/简报/What-if 基线）；What-if 1000 次 bootstrap：目标 12% 时少取消点估计 4 单、95% 区间 0–11 单；明确“非因果/非收益承诺”；未做多重比较校正的边界说明 |
| RAG / 引用核验 | SOP 检索：BGE dense + char TF-IDF → RRF → feature rerank；回答端句级 claim 审计：10 条回答 124 claims、78/78 数字 claim 有据、66 引用 claim、8 弱引用、0 无效引用；强化 prompt + 受校验引用修复后未标引用建议句 17/34 → 1/31（6 条触发、5 条采纳） |
| 用户研究 | 手机可用的应用内匿名测评：同意/背景 → 4 步任务 → 7 题 Likert + 4 题理解检查 → 管理员后台；截至 12/30 **8 人开始 / 4 人提交**（进行中，小样本；事件写入本地 SQLite） |

## 技术链路

```mermaid
flowchart LR
    Q[口语化问题] --> M[SQLite 3 轮记忆]
    M --> K[15 张指标卡 + 5 篇 SOP / BGE + TF-IDF → RRF/rerank]
    K --> A[LangGraph 五节点 · Tool-calling Agent]
    A -->|只读 SQL · 6 步 / 8 次工具预算| D[(SQLite 模拟订单 5,000 条)]
    D --> A
    A --> V[数字核验 + Claim 级审计 + 引用修复]
    V --> P[带依据的回答 / 会话持久化]
```

**核心技术点**：LangGraph；DeepSeek Tool Calling；BGE/FAISS + Hybrid RRF / reranker RAG；SQLite 多轮记忆；FastAPI/SSE；MCP；Docker Compose；pytest / CI / smoke；Wilson/bootstrap；claim 级引用审计与引用修复。

## 证据导航

- [PRD v0.1](docs/PRD_v0.1.md)：用户问题、产品边界、指标与验收
- [P1 首轮用户预试](docs/user_test_p1_review.md)：12 条记录，暴露“晚上几点”过度澄清
- [Q1 v0.3 用户预试报告](docs/user_test_v3_report.md)：12 条记录，暴露“最近”“提升收入”该答未答并修复
- [v0.7 50-case Agent 评测报告](docs/eval_agent_report_v07.md)：50 个 case / 54 个 run，自动初筛 50/50；含失败类型、分类通过率、数据边界
- [v0.7 评测迭代记录](docs/eval_agent_v07_iteration.md)：基线 39/50 → 修复 grounded 误报、取数阈值、最后一步收尾 → 50/50
- [v0.7 统计严谨性说明](docs/v0.7_statistics.md)：Wilson 区间、bootstrap What-if、样本量护栏与不承诺边界
- [v0.7 RAG 与 Claim 级核验说明](docs/v0.7_rag_claim_audit.md)：Hybrid RRF、feature/cross-encoder reranker、句级审计与边界
- [v0.7 工程可靠性与交付](docs/v0.7_engineering_delivery.md)：API v0.7 契约、`/ready`、离线 smoke、CI、故障矩阵、回滚清单
- [v0.7 面试讲解稿](docs/interview_project_story_v07.md)：30 秒 / 2 分钟版本、四个小故事、高频追问
- [v0.7 简历 bullet / 1 分钟自我介绍](docs/resume_bullets_v07.md)：4 条简历版、精简版、按岗位调整、投递红线
- [openapi_v0.7.json](docs/openapi_v0.7.json)：v0.7 Agent/Claim/检索元数据契约
- [v0.7 SOP 检索评测报告](docs/eval_rag_report_v07.md)：Dense / Lexical / Hybrid / Cross-encoder 对比
- [v0.7 Claim 级核验报告](docs/eval_claim_audit_report_v07.md)：10 条真实回答的 claim 审计
- [v0.6 Agent 轨迹评测报告](docs/eval_agent_report.md)：7 个 case / 8 个 run，7/7（历史快照）
- [SOP 检索评测报告](docs/eval_knowledge_report.md)：BGE vs TF-IDF，12 条同源手工查询
- [v0.6 发布说明](docs/v0.6_release_notes.md)：功能、指标、限制与迭代记录
- [OpenAPI v0.6 历史快照](docs/openapi_v0.6.json)
- [技术讲解提纲](docs/v0.6_agent_teaching.md)
- [v0.7 发布说明：场景问题库 + 动态追问](docs/v0.7_release_notes.md)
- [42 题场景问题清单](docs/question_library.md)
- [v0.7 工作台发布说明：总览 / 自动图表 / 简报 / What-if / 对比 / 评测中心](docs/v0.7_workbench_release_notes.md)
- [v0.7 应用内测评与管理员后台说明](docs/user_test_inapp_v0.7.md)
- [项目 README](README.md)：架构、启动方式、复现步骤

## 怎么读这些数字（边界）

- **模拟数据**：5,000 条 × 14 字段的模拟订单，不代表任何真实城市、平台或企业。
- **自建小样本**：50 个 Agent case、12 条文档级 + 18 条 chunk 级检索查询、2 位历史预试，以及进行中的应用内测评（截至 12/30 8 人开始 / 4 人提交），都是作者自己构建的小样本，不是独立 benchmark，不能外推为泛化准确率或完整用户研究。
- **自动初筛**：轨迹评测通过规则关键词、数值容差与结构判定，仍需要人工抽检语义；grounded 只核对数字是否有 SQL/口径依据，不代表因果合理。50/50 是单次自动初筛结果，不是独立准确率。
- **统计/引用**：What-if 是静态情景，bootstrap 只覆盖当前样本抽样不确定性；claim 审计是句级启发式词面核对，不是 NLI，弱引用 8 条仍待人工/语义抽检；hybrid 权重在 30 条同源回归集上校准。
- **临时公网链接**：测评通过临时隧道提供给受邀同学，不是生产部署；Docker Compose v0.7 已在本机重建实测 build / up，api 与 ui 均为 healthy；容器内未缓存 cross-encoder，auto 走 hybrid + feature rerank。

## 作者说明

从问题定义、指标卡/SOP、PRD、用户预试，到 LangGraph 编排、RAG、Memory、评测和测试，均由本人独立完成。项目不是公司项目，也没有把“模拟数据”包装成真实业务数据；所有结果均可按仓库文档复跑或人工核对。

> 联系方式见简历。建议先看 [项目 README](README.md)、[v0.7 发布说明](docs/v0.7_release_notes.md) 和 [工程可靠性与交付](docs/v0.7_engineering_delivery.md)；3 分钟演示视频将在补录后加入本页。
