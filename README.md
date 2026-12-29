# 网约车运营数据 AI 分析助手（v0.7，模拟数据）

> **招聘方看这里：[一页作品集 PORTFOLIO.md](PORTFOLIO.md)**（30 秒概览、结果指标、PRD、用户预试与评测证据导航）。

> **个人学习项目：全部数据由 Python 程序生成，不代表任何真实城市、平台或企业。**
>
> 输入口语化中文问题 → 能回答就生成 SQLite 查询并只读执行 → LLM 把查询结果说成一句明确的答案 → 信息不足时先澄清 → 用评测集和标准答案对照。

> **v0.4 新增（2026-12-28）**：FastAPI 服务层、15 张指标卡 TF-IDF 检索增强、SQLite 反馈闭环、JSONL 请求日志、pytest + GitHub Actions。详见 [v0.4 发布说明](docs/v0.4_release_notes.md)。
>
> **v0.5 新增（2026-12-28）**：OpenAI Tool Calling 多步 Agent（强制指标检索 → 自主 `run_sql` → 观察 → 最终回答 + trace）、`POST /api/v1/agent/ask`、独立 `agent_app.py` 演示页；全量 SQL 结果表的数字核验；30 个 pytest 用例。详见 [v0.5 发布说明](docs/v0.5_release_notes.md)。
>
> **v0.6 新增（2026-12-28）**：LangGraph 五节点工作流、SQLite 多轮会话记忆、BGE + FAISS 向量 SOP RAG（带 `[K#]` 引用）、SSE 步骤级流式接口、7 case / 8 run 的 Agent 轨迹评测、MCP server（3 个 tools）、Dockerfile + Compose；52 个 pytest 用例。详见 [v0.6 发布说明](docs/v0.6_release_notes.md)。
>
> **v0.7 新增（2026-12-29～30）**：**42 个场景问题 / 8 个分类**问题库、随机来一题、回答后 3 个动态追问；**运营总览 + 异常雷达 + 自动图表 + 一键简报 + What-if 试算 + 对比 + 评测中心**；**应用内用户测评（公共链接 / 7 题 Likert + 4 题理解检查 / 管理员后台）**；**50 条 Agent 分类评测 + 失败类型 + 派生数字 grounding 修复 + 最后一步强制收尾 + Wilson 区间 / What-if bootstrap + Hybrid RAG/reranker/Claim 级核验与引用修复**；**工程可靠性：API v0.7.0 契约 + `/ready` + 离线 smoke_check + CI 冒烟 + OpenAPI v0.7 + 故障矩阵/回滚清单**；当前 pytest **102 个**。详见 [问题库发布说明](docs/v0.7_release_notes.md)、[工作台发布说明](docs/v0.7_workbench_release_notes.md)、[应用内测评分发说明](docs/user_test_inapp_v0.7.md)、[50-case Agent 评测报告](docs/eval_agent_report_v07.md)、[统计严谨性说明](docs/v0.7_statistics.md)、[RAG 与 Claim 核验](docs/v0.7_rag_claim_audit.md)、[工程可靠性与交付](docs/v0.7_engineering_delivery.md)、[v0.7 面试稿](docs/interview_project_story_v07.md) 和 [完整问题清单](docs/question_library.md)。

## 项目简介

这是一个面向网约车运营场景的 AI 数据分析 Demo。项目用模拟网约车订单数据验证一条完整链路：

- 用户用自然语言提问，例如「各车型的平均成交价分别是多少？」「最近订单是不是变少了？」
- LLM 根据表结构、指标口径和边界规则，生成一条 SQL，或先提出澄清问题；
- 程序校验 SQL（只允许单条 SELECT，拒绝写操作），使用只读 SQLite 连接执行；
- LLM 根据查询结果生成简洁的中文答案，放在页面最上方；SQL 和结果表折叠到“查看依据”；
- 展开依据后仍可查看 SQL、表格、指标卡或柱状图；
- 用 12 道基础题 + 19 道口语化/多步/歧义题做评测；后者 v0.2 的总任务成功率为 19/19。

**当前阶段：本地可跑的 v0.7 工作台（6 个视图：运营总览 / 对话分析 / 一键简报 / What-if 试算 / 对比 / 评测中心；底层为 LangGraph + Tool-calling Agent + 指标卡 TF-IDF RAG + Hybrid BGE/FAISS + TF-IDF SOP RAG + 多轮记忆 + SSE + MCP + 评测 + 测试）。另支持 `?test=1` 应用内用户测评与 `?admin=1` 管理员后台；公共链接通过临时隧道（NPort）暴露。主项目仍是模拟数据；真实出租车数据是独立试点，见下。向量索引是本地 FAISS 文件，不是向量数据库服务；不是生产级部署。API 已对齐 v0.7.0 契约、`/ready`、离线 smoke 与 OpenAPI v0.7。Docker v0.7 已在本机重建并实测 api/ui healthy、容器内 smoke 20/20；容器数据卷与宿主机用户测数据分开，公网仍走宿主机服务。**

## 真实数据试点（独立；不是网约车，也不是当前数据）

`real_taxi/` 是另一个独立试点：用公开的哈尔滨出租车 GPS 衍生聚合表（**2015-01-03 至 2015-01-07，巡游出租车**）做问答。它不会替换本页的模拟网约车数据。

```powershell
python real_taxi\load_real_taxi.py
streamlit run real_taxi\app.py --server.port 8502
```

- 真实试点评测 22 题：可回答题 15/15 通过，应澄清题 7/7 输出 CLARIFY；
- 数据只放在本地，不提交 GitHub；许可以及来源限制见 [real_taxi/README.md](real_taxi/README.md)；
- 真实数据没有价格、天气、区域、平台、司机收入等字段，遇到这些问题会先澄清。

## v0.4 新增：接口、检索、反馈与测试

```text
问题 → 指标卡检索 Top-3 → Prompt（全量表结构 + 检索口径）
     → LLM 生成 SQL / CLARIFY → 只读 SQLite → LLM 回答 + 数字核验
     → FastAPI / Streamlit 返回 answer + SQL + 表格 + retrieval + timings
     → feedback（request_id）+ JSONL 请求日志
```

- **FastAPI 服务层**：Pydantic 请求/响应模型、OpenAPI/Swagger 文档、统一异常处理；`POST /api/v1/ask` 返回 answer、SQL、表格、检索卡、耗时和 grounded 标记；
- **指标卡检索**：`knowledge/metric_cards.json` 有 15 张卡片（指标定义、SQL 规则、边界、口语别名）；TF-IDF 字符 2–4 gram + cosine 相似度 + 少量边界规则重排，Top-3 注入 SQL Prompt；`GET /api/v1/metrics/search` 可单独调试；
- **反馈闭环**：`POST /api/v1/feedback`、`GET /api/v1/feedback/stats`，SQLite 按 `request_id` upsert；`feedback_store.py` 是本地演示实现；
- **可观测性**：`observability.py` 写本地 JSONL 日志（request_id、检索 id、行数、grounded、耗时、错误），不记密钥；
- **测试与 CI**：v0.4 时 24 个 pytest 用例（v0.5 增至 30 个）；GitHub Actions `.github/workflows/ci.yml`；API 测试用 FastAPI TestClient，不需要真实 LLM 或网络。

指标检索是**轻量、可解释的检索增强**：它只提供指标定义与边界提醒，不检索数据值；LLM 仍需生成 SQL，随后由程序执行、校验并核验回答数字。检索评测结果和局限见 [v0.4 发布说明](docs/v0.4_release_notes.md#指标检索同源手工回归集)。

## v0.6 新增：把 Agent 做成“有上下文、有依据、可观测”的应用

```text
用户问题
  ↓ LangGraph
memory（SQLite 读最近 3 轮会话）
  ↓
knowledge（BGE-small-zh 向量 → FAISS → 5 篇 SOP / 18 chunks，带 [K#]）
  ↓
agent（v0.5 Tool-calling 循环：指标卡检索 + 只读 SQL，6 步 / 8 次工具）
  ↓
verify（数字核验 + 引用编号核对）
  ↓
persist（回答写回 SQLite 会话记忆）
```

- **LangGraph 工作流**（`graph_workflow.py`）：显式的 `memory → knowledge → agent → verify → persist`；`GET /api/v1/agent/workflow` 可拿节点与 Mermaid（`docs/agent_workflow.mmd`）；`trace` 保留工具调用，响应有 `workflow_trace` 和 `engine=langgraph`；
- **多轮记忆**（`session_store.py`）：最近 3 轮 question/answer 存入 SQLite，下轮带 `session_id` 即可追问“那快车呢？”；`memory_used`、`memory_saved`、`GET /api/v1/sessions/{id}`；Prompt 明确旧数字不是本轮证据；
- **混合 SOP RAG + 可选精排**（`vector_rag.py` + `knowledge/playbooks/`）：5 篇运营 SOP → 18 个 chunk；BGE dense + char TF-IDF 两路 → RRF(k=60) → feature rerank（默认 hybrid，chunk 级 18/18、MRR 1.0）；本地缓存 BGE reranker 时可显式用 cross-encoder（小样本未超过 feature，不默认）；无模型缓存自动退回 lexical，报告 `knowledge_backend`；带 `[K#]` 引用；
- **SSE 流式**：`POST /api/v1/agent/stream`，事件从 `workflow_started`、`memory_loaded`、`knowledge_retrieved`、`tool_start/tool_result` 到 `verify_completed`、`workflow_completed`、`done`；Streamlit 用同一 `on_event` 回调在步骤间即时刷新；
- **Agent 轨迹评测**（`eval_agent.py`）：v0.6 的 7-case / 8-run 回归集扩为 v0.7 的 **50 个 case / 54 个 run、6 个类别**（精确查数 / 分组对比 / 多步诊断 / 边界澄清 / 安全隐私 / 多轮记忆）；2026-12-30 自动初筛 **50/50 通过**、有数据 run grounded 1.0、平均 3.98 步 / 2.91 次工具 / 6.45 秒；**作者自建自动初筛，不是独立 benchmark；规则通过不等于语义正确**。详见 [50-case 评测报告](docs/eval_agent_report_v07.md) 与 [评测迭代记录](docs/eval_agent_v07_iteration.md)；
- **SOP 检索评测**（`eval_knowledge.py`）：12 条同源手工查询上 BGE dense Top-1 **12/12**、TF-IDF **6/12**（Top-3 都是 12/12）；不是独立 benchmark；
- **MCP server**（`mcp_server.py`）：`search_metric_guidance`、`search_knowledge`、`run_sql` 三个 tools，stdio；可被 Claude Desktop/Cursor 等 MCP 客户端直接使用；
- **Docker**：`Dockerfile` + `docker-compose.yml`（api:8000、ui:8505、named volume、healthcheck、SQLite/日志/Embedding 缓存路径）；**v0.7 已重建并实测 `docker compose build` + `up -d`，api/ui 均 healthy；容器内 `smoke_check.py` 20/20、`/ready` 200**；容器只预热 BGE 小模型、未缓存 cross-encoder（auto 走 hybrid + feature rerank）；因本机网络直连 Docker Hub 超时，默认基础镜像改用 `docker.1ms.run/library/python:3.13-slim`、apt 用清华源。

完整的产品价值、指标与限制：[v0.6 发布说明](docs/v0.6_release_notes.md)；技术讲解：[v0.6 Agent 技术讲解提纲](docs/v0.6_agent_teaching.md)。

## v0.7 新增：场景问题库 + 运营分析工作台

底层 LangGraph / RAG / SQL / memory 主链路不变，交互层扩成 6 个视图：

- **场景问题库**（`question_library.py`）：8 个场景、42 个问题——运营总览、时段与趋势、区域与车型、天气与路况、司机与供给、经营诊断、多轮与对比、边界与安全。左侧栏先选场景，再点问题；每次只显示当前场景的 4–6 个，避免堆 42 个按钮。
- **🎲 随机来一题**：从全部问题里随机抽一个。
- **动态追问**：每次回答后显示 3 个可点击的下一个问题。规则结合“当前问题 + 回答中出现的实体”（如机场、雪天、最近7天），点击后沿用同一 `session_id` 继续多轮；不是固定 4 条示例，也没有额外 LLM 调用。
- **边界场景也入库**：昨天/真实市场等超范围问题、写操作诱导、不可承诺建议，用来演示 Agent 什么时候应该拒答/澄清。
- **📊 运营总览**（`analytics.py`）：近 7 天 KPI、全量基线、异常雷达（区域 × 时段 × 车型，样本 ≥ 30 单；每风险给 Wilson 95% CI，并提示未做多重比较校正）、趋势/时段/区域/车型/司机/天气图表；异常卡片可一键让 Agent 分析。
- **自动图表**（`auto_charts.py`）：从本轮成功 SQL 的结果自动选指标和图表（折线/柱状），随回答展示；rerun 不重复查库。
- **🧾 一键简报**（`briefing.py`）：近 7 天摘要 + 3 个发现 + 3 条试验方向 + 数据局限；可下载 Markdown。
- **⚗️ What-if 试算**：选区域/时段/车型，设目标取消率，按当前订单量/均价做静态情景计算（明确不是因果预测）；基线给 Wilson 95% CI，结果给 1000 次 bootstrap 的 95% 区间。
- **⚖️ 对比**：区域、车型、天气、司机类型任选两个对象，比较订单量、取消率、成交均价。
- **🧪 评测中心**（`eval_center.py`）：汇总 v0.7 50-case Agent 评测的分类通过率、旧 v0.6 7/7 快照、BGE/TF-IDF 检索评测、用户预试摘要与报告链接。
- **导出**：侧栏可导出当前对话 Markdown；简报可下载；执行轨迹顶部新增一行“执行时间线”。

完整清单见 [docs/question_library.md](docs/question_library.md)；问题库/动态追问见 [v0.7 发布说明](docs/v0.7_release_notes.md)；总览/图表/简报/What-if/对比/评测中心见 [工作台发布说明](docs/v0.7_workbench_release_notes.md)。

## v0.7 应用内用户测评：发链接、自动记录、后台看结果

- **测试者入口（手机可用）**：公共链接带 `?test=1` → 阅读「这是什么 / 要你做什么 / 隐私」并勾选同意 → 填匿名背景 → 任务说明页 → 按页面顶部「第几步」提示做 4 步（总览 → 提问+追问 → 简报 → What-if）→ 页面底部「下一步」→ 7 题 Likert + 推荐意愿 + 4 题理解检查 + 4 题开放反馈 → 提交。测评模式不再依赖侧栏，手机也能按顺序完成。
- **手机 / 微信**：微信会拦截陌生临时域名（显示「申请恢复以下网页」）；这是微信规则，不是网页坏了。请让同学**长按链接复制 → 手机浏览器粘贴打开**；若一直显示 `CONNECTING` 则刷新一次。
- **自动记录**：`data/user_test_v0.7.db` 的 `participants / events / responses` 三张表。事件包括开始、打开过哪些视图、实际提问、是否动态追问、问卷提交；不记录姓名/手机号。
- **管理员后台**：只在本机用 `http://127.0.0.1:8505/?admin=1` 打开，输入 `data/user_test_admin_key.txt` 中的口令。后台显示：开始人数、提交人数、完成率、7 题评分（均值/中位数/范围）、理解题正确率、各视图打开人数、提问/追问次数、背景分布、开放反馈，并可下载 CSV。
- **数据保存**：SQLite 在 `data/user_test_v0.7.db`；原始数据和口令文件都被 `.gitignore` 排除，不提交到仓库。
- **可靠性**：临时公共链接依赖本机 Streamlit 进程 + NPort 隧道，停止/过期后失效；需要重启时按 [应用内测评分发说明](docs/user_test_inapp_v0.7.md) 操作。

## v0.5 新增：Tool-calling Agent

```text
用户问题
  ↓
Step 1：强制调用 search_metric_guidance（RAG / 指标卡检索）
  ↓
模型决定调用 run_sql（可多次）→ 读结果 → 再决定下一步
  ├─ 若检索后想直接回答但尚未查数：强制/提醒先执行至少一条只读 SQL
  └─ 工具预算：默认 6 步、最多 8 次工具调用
  ↓
最终答案 → 数字对照所有 SQL 结果表核验 → trace + timings + usage 返回
```

- `agent.py`：OpenAI tool calling 循环。工具为 `search_metric_guidance`（只返回口径卡）和 `run_sql`（复用 v0.4 的 SELECT/CTE 校验、只读连接、100 行上限）；
- `POST /api/v1/agent/ask`：返回 `answer`、`trace`（每次工具调用及 SQL/行数/预览）、`retrieval`、`grounded`、`ungrounded_numbers`、`timings_ms`、`usage`，v0.7 增加 `claim_audit`（句级数字/引用审计）、`citation_repair`（引用修复是否触发/采纳）和 `knowledge_backend`；
- `agent_app.py`：独立演示页，展示回答、执行轨迹、检索卡与数字核验；
- 数字核验覆盖本次所有 SQL 结果表；若发现工具结果中没有的数字，会在 `grounded=false` + `ungrounded_numbers` 中标记（仅标记，不自动修改答案）；
- 真实示例：`docs/agent_example_response.json`（“哪个小时的订单取消率最高？”：4 步模型、3 次工具调用、grounded=true）。

示例问题：「帮我分析机场订单的时段、车型和取消率，找出一个最值得优化的方向。」一次真实运行中，Agent 自主做了 5 步、7 次工具调用（1 次检索 + 6 条 SQL），并返回基于结果的限制与试验方向。

## 已实现的功能

- `api.py`：`/health`（liveness）、`/ready`（就绪：SQLite 行数 + SOP chunks）、`/api/v1/ask`、`/api/v1/agent/ask`、`/api/v1/agent/stream`、`/api/v1/agent/workflow`、`/api/v1/knowledge/search`、`/api/v1/sessions/{id}`、`/api/v1/metrics/search`、`/api/v1/feedback`、`/api/v1/feedback/stats`；v0.7 响应模型暴露 claim 审计、引用修复与 hybrid rerank 元数据；
- `graph_workflow.py`：v0.6 LangGraph 五节点编排；`session_store.py`：SQLite 多轮记忆；`vector_rag.py`：BGE dense + char TF-IDF → RRF → feature rerank（可选 BGE cross-encoder）SOP 检索、citation；`knowledge/playbooks/`：5 篇 SOP；
- `agent.py`：Tool-calling Agent loop（6 步/8 次工具默认预算）、指标检索/RAG、只读 SQL 工具、trace、全结果表 grounded 校验；`agent_app.py`：带 42 题场景问题库、动态追问的 Streamlit 演示页；
- `mcp_server.py`：stdio MCP server；`Dockerfile` / `docker-compose.yml`：容器化交付（v0.7 已重建并实测 api/ui healthy）；`eval_agent.py` / `eval_rag_v07.py`：轨迹与检索评测；`smoke_check.py`：不调用 LLM 的离线发布冒烟；
- `knowledge/metric_cards.json`：15 张指标口径卡；`metric_retriever.py`：TF-IDF + cosine 检索与检索上下文组装；
- `pipeline.py`：检索 → SQL → 执行 → 回答 → 日志的统一编排，供 API/测试使用；
- `feedback_store.py`：本地 SQLite 反馈 upsert 与统计；`observability.py`：JSONL 请求日志；
- `tests/`：SQL 安全、检索、grounded 校验、pipeline、API、反馈、Agent loop、会话记忆、向量/混合 RAG、LangGraph、SSE、MCP、评测评分、问题库/追问、分析/图表/简报/导出、用户测试存储、50-case 评测集/失败分类/派生数字 grounded/最后一步收尾、Wilson 区间/bootstrap、claim 级核验与引用修复、API 契约/就绪检查/降级/冒烟共 102 个测试；
- 生成 5,000 行 × 14 列、可复现的模拟网约车运营数据；
- 将 CSV 导入 SQLite `rides` 表；
- 手写 6 条 SQL，覆盖筛选、分组、聚合、排序和口径对比；
- 调用 OpenAI 兼容的大模型 API，把中文问题转为 SQL；
- SQL 安全校验 + 只读连接 + 最多返回 100 行；
- 口语化提示词 v0.2：支持同义表达、默认统计口径、多步比较，以及信息不足/超出范围时的 `CLARIFY` 回复；
- Streamlit 页面：**42 题场景问题库 + 随机来一题 + 回答后 3 个动态追问**，也支持自然语言输入；展示模型 SQL、表格、单值指标卡、多类别柱状图、澄清提示、数据字典展开查看；
- v0.3 回答层：查询后追加一次 LLM 解读，默认直接给结论；数字自动检查是否出现在查询结果中；SQL/表格收进“查看依据”；
- 12 条 Text-to-SQL 评测：自动初筛 12/12 通过，且人工检查生成 SQL 语义正确。
- 19 条口语化评测：可直接回答题 15/15 通过，应澄清题 4/4 输出澄清；v0.1 基线总任务成功 15/19，v0.2 为 19/19。
- v0.3 回答层评测：模拟数据 15 道可回答题中，15 条回答包含期望答案，15 条数字有依据；平均 24.7 字、最长 47 字，平均生成 0.68 秒。真实出租车试点的 15 道可回答题同样 15/15 且数字有依据。

## 技术栈

- Python 3.13、pandas 3.1.2
- SQLite（Python 内置 `sqlite3`）
- openai SDK（DeepSeek 的 OpenAI 兼容接口）
- OpenAI Tool Calling / Function Calling（v0.5 Agent 工具循环）
- LangGraph 1.3（v0.6 工作流编排；StateGraph + 节点 trace）
- FastEmbed 0.10 + BGE-small-zh-v1.5（512 维 ONNX embedding）+ FAISS 1.16（本地余弦索引）
- MCP 2.4（`MCPServer`，stdio）
- SSE / `StreamingResponse` + `asyncio.to_thread`（步骤级事件流）
- Docker 29.10 + Docker Compose v5.8（本机 build + up + 两个容器 healthy 实测）
- python-dotenv
- FastAPI 0.169、Pydantic 2.14、Uvicorn 0.58（OpenAPI/Swagger）
- scikit-learn 1.10（TF-IDF + cosine 指标检索）
- Streamlit 1.69
- pytest 9.2、httpx 0.29（单元/接口测试）
- Git / GitHub Actions（版本管理与 CI）

## 快速开始

下面以 Windows PowerShell 为例。

```powershell
cd C:\Users\28959\Documents\taxi-data-ai-copilot

py -3.13 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
python generate_data.py
python load_to_sqlite.py

Copy-Item .env.example .env
notepad .env   # 填入自己的 LLM_API_KEY，保存并关闭
streamlit run app.py
```

浏览器会打开 `http://localhost:8501`（如果没有自动打开，请手动访问）。

> `.env` 是本地密钥文件，已在 `.gitignore` 中排除，**不要提交到 Git，也不要把 Key 发给任何人**。模型服务可替换为任意 OpenAI 兼容接口，只需改 `.env` 中的 Base URL 和模型名。

### FastAPI 服务与 Swagger

```powershell
uvicorn api:app --reload --port 8000
# Swagger: http://127.0.0.1:8000/docs

$r = Invoke-RestMethod -Uri http://127.0.0.1:8000/api/v1/ask `
  -Method Post -ContentType 'application/json' `
  -Body '{"question":"下雪天取消率是多少？","top_k":3}'
$r.answer; $r.sql; $r.retrieval

Invoke-RestMethod 'http://127.0.0.1:8000/api/v1/metrics/search?q=昨天哪个时段订单最多？&top_k=3'

# 提交反馈与统计（用 /api/v1/ask 返回的 request_id）
Invoke-RestMethod -Uri http://127.0.0.1:8000/api/v1/feedback `
  -Method Post -ContentType 'application/json' `
  -Body '{"request_id":"req_你的id","helpful":true,"comment":"回答清楚"}'
Invoke-RestMethod 'http://127.0.0.1:8000/api/v1/feedback/stats'
```

`/api/v1/ask` 返回 `request_id`、`type`、`answer`、`sql`、表格 `rows`、`retrieval`、`timings_ms`、`grounded`。`top_k=0` 可关闭检索增强（便于对照）。

```powershell
# Agent 演示页（可以和 app.py 同时开）
streamlit run agent_app.py --server.port 8505

# Agent API
$a = Invoke-RestMethod -Uri http://127.0.0.1:8000/api/v1/agent/ask `
  -Method Post -ContentType 'application/json' `
  -Body '{"question":"帮我分析机场订单的时段、车型和取消率，找出一个最值得优化的方向。","max_steps":6}'
$a.answer; $a.trace | Select-Object step,tool,ok,row_count
```

`/api/v1/agent/ask` 额外返回 `trace`（工具调用、SQL、行数、预览）、`ungrounded_numbers` 和 `steps`。

```powershell
# v0.6 多轮会话：不传 session_id 会自动创建并返回
$r1 = Invoke-RestMethod -Uri http://127.0.0.1:8000/api/v1/agent/ask `
  -Method Post -ContentType 'application/json' `
  -Body '{"question":"机场订单的取消率是多少？"}'
$r1.session_id; $r1.answer

$r2 = Invoke-RestMethod -Uri http://127.0.0.1:8000/api/v1/agent/ask `
  -Method Post -ContentType 'application/json' `
  -Body ('{"question":"那快车呢？","session_id":"' + $r1.session_id + '"}')
$r2.memory_used; $r2.answer

# 查看某次会话历史
Invoke-RestMethod ("http://127.0.0.1:8000/api/v1/sessions/" + $r1.session_id)

# 查看 SOP 向量检索（带 K1/K2/K3 引用）
Invoke-RestMethod 'http://127.0.0.1:8000/api/v1/knowledge/search?q=机场订单取消率怎么排查？&top_k=3'

# SSE 流式（PowerShell 7；-N 关闭缓冲；ctrl+c 退出）
curl.exe -N -X POST http://127.0.0.1:8000/api/v1/agent/stream `
  -H "Content-Type: application/json" `
  -d '{"question":"哪个小时的订单取消率最高？","max_steps":6}'
```

### Docker / Compose（本机实测：api/ui 均 healthy）

```powershell
Copy-Item .env.example .env   # 填 LLM_API_KEY
docker compose up --build
# API + Swagger: http://localhost:8000/docs
# Streamlit UI:  http://localhost:8505
```

> 默认基础镜像走 `docker.1ms.run/library/python:3.13-slim`、pip 走清华源、apt 走 `mirrors.tuna.tsinghua.edu.cn`，以适配本机网络。换网络时可覆盖：
> `docker compose build --build-arg PYTHON_IMAGE=python:3.13-slim`
> 服务只绑定 `127.0.0.1`，不暴露到外部网络。当前容器是本地演示，不是生产部署。

### MCP server（stdio）

```powershell
python mcp_server.py   # stdio，供 Claude Desktop / Cursor 等 MCP 客户端配置
```

客户端配置示例（按你自己的路径改 `command`/`args`/`cwd`）：

```json
{
  "mcpServers": {
    "taxi-ops-agent": {
      "command": "python",
      "args": ["C:/Users/28959/Documents/taxi-data-ai-copilot/mcp_server.py"],
      "cwd": "C:/Users/28959/Documents/taxi-data-ai-copilot"
    }
  }
}
```

### 命令行方式

不打开网页也可以让模型生成并执行 SQL：

```powershell
python generate_sql.py "哪个小时的订单量最高？"
python generate_sql.py "不同天气的订单取消率分别是多少？"
python generate_sql.py "最近订单是不是变少了？"   # 按默认口径比较最近 7 天与前 7 天
```

### 运行评测

```powershell
python eval_sql.py
python eval_colloquial.py       # v0.1 基线
python eval_colloquial_v2.py    # v0.2 口语化 + 澄清（历史快照；见下方说明）
python eval_answers.py          # v0.3 回答层
python real_taxi\eval_real_answers.py  # v0.3 真实出租车回答层
python eval_agent.py --workers 4  # v0.7 真实 LLM Agent 轨迹评测（50 case / 54 run，4 路并发）
python eval_knowledge.py        # v0.6 SOP 检索：BGE dense vs TF-IDF（12 条同源查询）
python eval_retrieval.py        # v0.4 指标检索回归
python -m pytest -q             # v0.4 单元/API 测试（不调用 LLM，不联网）
```

评测结果保存到 `docs/eval_results_latest.json`、`docs/eval_colloquial_baseline.json`、`docs/eval_colloquial_v2.json`、`docs/eval_answers_v1.json` 和 `docs/eval_retrieval_v1.json`。回答层说明见 `docs/answer_layer_report.md`。

> **不要把历史快照当成当前代码的实时分数**：`docs/eval_colloquial_v2.json` 与 `docs/eval_answers_v1.json` 是 12-27 v0.2/v0.3 时期的快照，早于后来 Q1 用户预试的提示词调整（C16“最近”默认比较 7 天、C18“提升收入”改为诊断 SQL，见 `eval_followup_v1.json`）。v0.4 还加入了 TF-IDF 指标检索，因此原 19 题期望不能直接与当前提示词混算。
>
> v0.4 的检索回归：主指标 Top-1 **16/19**、Top-3 **19/19**；检索开/关复跑显示原有 15 条可回答 SQL 题均为 **15/15** 自动初筛通过，C17/C19 均输出澄清；C16/C18 按 Q1 后的新口径改为直接回答/诊断 SQL。完整说明见 [v0.4 发布说明](docs/v0.4_release_notes.md)。对比文件：`docs/eval_colloquial_v2_no_retrieval.json`（top_k=0）、`docs/eval_colloquial_v2_rag_v04.json`（top_k=3）。

### 用户任务测试

测试控制台 `user_test_app.py` 用于对比 v0.1 和 v0.2（需管理员在场，按参与者编号自动交叉安排版本顺序）：

```powershell
streamlit run user_test_app.py --server.port 8503
```

记录写入 `docs/user_test_records.csv`（本地，不提交真实用户数据）。方案和字段见 `docs/user_test_plan_v0.2.md`。**已完成 P1 一位参与者的 12 条预试记录；这是单参与者结果，不是 3~5 人的完整测试。** 详见 `docs/user_test_summary.md` 和 `docs/user_test_p1_review.md`。

收集完真实记录后运行 `python analyze_user_test.py`，会生成 `docs/user_test_summary.md` 和 `docs/user_test_summary.json`。没有记录时脚本会明确报“还没有真实测试记录”，不会生成虚构结果。

### v0.3 回答呈现方式测试

`user_test_v3_app.py` 的 v0.3 测试已按反馈简化：**只做一组 6 题，全部显示“一句话回答 + 折叠依据”**（Q1 早先 6 条旧的“只有结果表”记录保留作历史对照）：

```powershell
streamlit run user_test_v3_app.py --server.port 8504
```

方案见 [docs/user_test_plan_v0.3.md](docs/user_test_plan_v0.3.md)。记录存到 `docs/user_test_v3_records.csv`（本地匿名）；运行 `python analyze_user_test_v3.py`。**Q1 的 12 条记录已完成（6 条旧结果表 + 6 条新回答）；新回答前 4 题清晰度 5 分，后 2 题 1 分，修复见 [v0.3 用户测试报告](docs/user_test_v3_report.md)。**

## 数据说明

`data/rides.csv`：5,000 行 × 14 列，由 `generate_data.py` 以 `random seed = 42` 生成，可重复。模拟时间范围 2026-01-01 至 2026-03-31；节假日标记也是模拟的，不代表真实法定日历。

| 字段 | 含义 |
|---|---|
| `order_id` | 模拟订单号 |
| `order_time` | 下单时间（YYYY-MM-DD HH:MM:SS） |
| `hour` | 下单小时（0–23） |
| `region` | 模拟上车区域：高新区、老城区、机场、火车站、大学城、会展中心、其他 |
| `distance_km` | 模拟行驶距离（公里） |
| `duration_min` | 模拟行程时长（分钟）；取消订单为 NULL |
| `price` | 模拟订单价格（元）；取消订单为 NULL |
| `car_type` | 特惠车 / 快车 / 专车 |
| `driver_type` | 全职 / 转行 |
| `weather` | 晴 / 多云 / 雨 / 雪（按天模拟） |
| `road_ice` | 是否道路结冰（0/1） |
| `is_weekend` | 是否周末（0/1） |
| `is_holiday` | 是否模拟节假日（0/1） |
| `is_cancelled` | 是否取消（0/1） |

**指标口径**：

- 「订单量」默认统计全部订单（含取消）；
- 「成交订单」= `is_cancelled = 0`；计算成交均价/时长时必须排除取消订单；
- 「取消率」= `AVG(is_cancelled) * 100`。

## 数据中的模拟规律（仅用于验证分析流程）

- 订单量最高的小时：18 点（447 单），之后是 19 点、17 点、20 点、16 点；
- 全部订单量最高的区域：老城区（1,120 单）；成交订单量最高仍是老城区（1,037 单）；
- 成交均价最高车型：专车（56.27 元）；快车 35.40 元；特惠车 24.04 元；
- 取消率最高天气：雪天 19.35%，晴天 6.42%；
- 机场平均成交价最高（76.12 元），但其平均距离也最长（25.06 km）——比较时需控制距离因素，不能直接说区域加价；
- 以上均为**模拟数据**的统计结果，不是真实城市/平台结论。

## 评测结果

`eval_cases.json` 有 12 条问题，覆盖时段、区域、成交订单口径、车型均价、天气取消率、道路结冰、周末占比、平均距离等。

最近一次结果：

```text
总计：12  可执行：12  自动初筛通过：12
```

说明：

- 自动初筛只是检查期望值是否出现在返回表中，是轻量级 smoke check；
- 我人工检查了 12 条 SQL，语义均正确；
- 样本只有 12 条，数据是模拟的，不能当成真实业务准确率；
- 后续计划继续扩充到 30 条并补充更多失败案例。

### 口语化与歧义处理评测（v0.1 → v0.2）

`eval_colloquial_cases.json` 有 19 条：10 条口语化题、5 条多步分析题、4 条歧义/越界题。同一测试集上的单次结果：

| 指标 | v0.1 旧提示词 | v0.2 新提示词 |
|---|---:|---:|
| 可直接回答题 | 15/15 | 15/15 |
| 应澄清题正确处理 | 0/4 | 4/4 |
| 总任务成功 | 15/19（78.9%） | 19/19（100%） |
| 误澄清 | — | 0/15 |
| 19 题总 token | 17,453 | 31,965（+83%） |

v0.2 主要改进是：对“最近订单变少了吗”“昨天哪个时段最多”“帮我提升机场单收入”“哈尔滨现在的网约车市场怎么样”等缺少信息、超出范围或需要经营建议的问题，先说清限制并询问，**不再硬写一条 SQL 冒充答案**。15 道可直接回答题的答案正确率没有提升（原本已经 15/15）。

这是 19 题、单个模型、模拟数据的一次小规模对比；v0.2 提示词更长，token 成本增加约 83%，不能外推到真实业务准确率。详见 [口语化评测报告](docs/eval_colloquial_report.md)。

用户测试后又给 v0.2 补了“日常时段词默认口径”（v0.2.1，例如晚上=18–23点），避免把“晚上几点最忙？”误判为必须澄清；原 19 题复测仍为可直接回答 15/15、应澄清 4/4，平均 0.86 秒、总 token 34,193。用户测试首轮（仅 P1 一人）显示 v0.1 自动正确 2/6、v0.2 5/6，边界题 0/3→3/3；详见 [P1 首轮审查](docs/user_test_p1_review.md)。**单参与者预试，不是完整用户研究。**

**用户反馈后的再次调整**：Q1 的 v0.3 测试显示，前 4 道直接回答题清晰度都是 5 分，但“最近订单是不是变少了”和“帮我提升机场订单收入”被旧规则要求澄清，清晰度只有 1 分。已改为：①“最近”默认最近 7 天对比前 7 天并直接回答（373 vs 382 单，少 9 单，-2.36%）；②“提升收入”先生成机场诊断 SQL，再给基于数据的 2~3 条建议，明确是试验方向、不保证效果。详见 [v0.3 用户测试报告](docs/user_test_v3_report.md)。

## 项目文档

- [产品需求文档（PRD v0.1）](docs/PRD_v0.1.md)
- [面试项目讲述稿](docs/interview_project_story.md)
- [口语化评测报告](docs/eval_colloquial_report.md)
- [v0.3 回答层报告](docs/answer_layer_report.md)
- [v0.3 用户测试方案](docs/user_test_plan_v0.3.md)
- [v0.3 用户测试结果与两道题的修复](docs/user_test_v3_report.md)
- [用户任务测试方案](docs/user_test_plan_v0.2.md)
- [用户任务测试汇总（P1 单人预试）](docs/user_test_summary.md)
- [用户任务测试首轮审查（含异常与修正）](docs/user_test_p1_review.md)
- [真实数据源调研与试核验记录](docs/real_data_pilot.md)（尚未接入主项目）
- [Day 1 学习复盘](docs/day1_notes.md)
- [v0.4 发布说明（接口、检索、反馈、测试与证据）](docs/v0.4_release_notes.md)
- [v0.4 指标检索评测报告](docs/eval_retrieval_report.md)
- [v0.4 新技术栈讲解提纲](docs/v0.4_stack_teaching.md)
- [v0.5 发布说明（Tool-calling Agent）](docs/v0.5_release_notes.md)
- [v0.5 Agent 技术讲解提纲](docs/v0.5_agent_teaching.md)
- [v0.6 发布说明：七项技术的理由、用户价值、证据与边界](docs/v0.6_release_notes.md)
- [v0.6 Agent 技术讲解提纲](docs/v0.6_agent_teaching.md)
- [v0.6 Agent 轨迹评测报告](docs/eval_agent_report.md)
- [v0.7 50-case Agent 轨迹评测报告](docs/eval_agent_report_v07.md)（含基线 / 迭代快照）
- [v0.7 评测迭代记录：从 39/50 到 50/50 修了哪些真问题](docs/eval_agent_v07_iteration.md)
- [v0.7 统计严谨性：Wilson 区间、What-if bootstrap、样本量护栏](docs/v0.7_statistics.md)
- [v0.7 RAG 与 Claim 级核验：Hybrid / reranker / 句级审计](docs/v0.7_rag_claim_audit.md)
- [v0.7 工程可靠性与交付：API 契约 / 就绪探针 / 冒烟 / 故障矩阵](docs/v0.7_engineering_delivery.md)
- [v0.7 面试讲解稿：30 秒 / 2 分钟 / 高频追问](docs/interview_project_story_v07.md)
- [v0.7 简历 bullet / 1 分钟自我介绍 / 投递速查](docs/resume_bullets_v07.md)
- [v0.7 OpenAPI 快照](docs/openapi_v0.7.json)
- [v0.7 SOP 检索评测报告](docs/eval_rag_report_v07.md)（Dense vs Lexical vs Hybrid vs Cross-encoder）
- [v0.7 Claim 级核验报告](docs/eval_claim_audit_report_v07.md)（10 条真实回答、124 条 claim；未标引用建议句 17/34 → 1/31）
- [v0.6 SOP 检索评测报告](docs/eval_knowledge_report.md)
- [v0.6 LangGraph 流程图](docs/agent_workflow.mmd)
- [v0.7 第一步发布说明：场景问题库 + 动态追问](docs/v0.7_release_notes.md)
- [v0.7 完整问题清单（42 题 / 8 个场景）](docs/question_library.md)
- [v0.7 工作台发布说明：运营总览 + 自动图表 + 一键简报 + What-if + 对比 + 评测中心](docs/v0.7_workbench_release_notes.md)
- [v0.7 用户测试方案（待招募）](docs/user_test_plan_v0.7.md)
- [v0.7 应用内测评与管理员后台使用说明](docs/user_test_inapp_v0.7.md)
- [v0.7 用户测试招募文案](docs/user_test_recruitment_v0.7.md)
- [v0.7 用户测后问卷](docs/user_test_questionnaire_v0.7.md)
- [v0.7 用户测试记录表模板](docs/user_test_record_template_v0.7.csv)

## 项目结构

```text
taxi-data-ai-copilot/
├─ app.py                         # Streamlit 演示页面
├─ generate_data.py               # 生成可复现模拟数据
├─ load_to_sqlite.py              # CSV → SQLite
├─ generate_sql.py                # v0.2 命令行：SQL / 澄清；同时提供只读执行与校验函数
├─ assistant_v2.py                # 解析 SQL / CLARIFY，并把检索到的指标卡注入提示词
├─ metric_retriever.py            # v0.4 TF-IDF 指标检索 + 边界规则 + 检索上下文
├─ knowledge/metric_cards.json    # v0.4 15 张指标口径卡（定义/SQL 规则/边界）
├─ pipeline.py                    # v0.4 检索→SQL→执行→回答→日志编排
├─ agent.py                       # v0.5 Tool-calling Agent loop + trace + 数字核验
├─ graph_workflow.py              # v0.6 LangGraph：memory→knowledge→agent→verify→persist
├─ session_store.py               # v0.6 SQLite 多轮会话记忆
├─ vector_rag.py                  # v0.7 BGE + TF-IDF → RRF → feature/cross reranker + citations
├─ build_knowledge_index.py       # v0.6 SOP 分块与 embedding 构建
├─ knowledge/playbooks/           # v0.6 5 篇运营 SOP（18 个 chunks）
├─ mcp_server.py                  # v0.6 MCP server（3 tools, stdio）
├─ Dockerfile / docker-compose.yml# v0.7 容器化（本机重建实测 api/ui healthy + 容器内 smoke）
├─ agent_app.py                   # v0.7 可连续追问的 Agent 演示页（问题库/动态追问/记忆/引用/轨迹）
├─ question_library.py            # v0.7 42 题场景问题库 + 动态追问规则
├─ analytics.py                   # v0.7 只读分析：KPI/异常雷达/趋势/What-if 计算
├─ stats_utils.py                  # v0.7 Wilson 置信区间（0–100 百分比标度）
├─ claim_verifier.py               # v0.7 句级数字/引用审计（启发式，不冒充 NLI）
├─ auto_charts.py                 # v0.7 从成功 SQL 结果自动选图表
├─ briefing.py                    # v0.7 一键近 7 天运营简报 + Markdown
├─ export_utils.py                # v0.7 对话导出 Markdown
├─ eval_center.py                 # v0.7 评测中心摘要读取
├─ user_test_store.py             # v0.7 应用内测评 SQLite + 事件 + 响应 + 管理员口令
├─ user_test_schema.py            # v0.7 测评 7 题 Likert + 4 题理解检查
├─ api.py / api_models.py         # v0.4 FastAPI 服务 + Pydantic 模型
├─ feedback_store.py              # v0.4 SQLite 反馈 upsert 与统计
├─ observability.py               # v0.4 JSONL 请求日志
├─ eval_retrieval.py / eval_retrieval_cases.json  # v0.4 指标检索回归
├─ eval_agent.py / eval_agent_cases.json       # v0.7 50-case Agent 轨迹评测 + 失败分类
├─ eval_rag_v07.py / eval_rag_chunk_cases.json # v0.7 SOP 检索 Dense/Lexical/Hybrid/Rerank
├─ eval_claim_audit.py             # v0.7 claim 级核验（10 条真实回答）
├─ eval_knowledge.py / eval_knowledge_cases.json # v0.6 SOP 检索评测
├─ smoke_check.py                 # v0.7 离线发布冒烟：产物/健康/就绪/检索/契约（不调用 LLM）
├─ tests/                          # pytest 单元/接口/Agent/记忆/RAG/MCP/问题库/分析/用户测试/50-case 评测/统计/claim 核验/可靠性 测试（102 个）
├─ .github/workflows/ci.yml        # v0.4 GitHub Actions
├─ prompts/sql_assistant_v2.txt    # v0.2 系统提示词
├─ answer_layer.py                # v0.3 结果 → 简短结论 + 数字核验
├─ prompts/answer_writer_v1.txt    # v0.3 回答写作提示词
├─ eval_sql.py                    # 12 条评测脚本
├─ eval_cases.json                # 问题、期望答案、参考 SQL
├─ eval_colloquial.py              # 19 题 v0.1 基线评测
├─ eval_colloquial_v2.py           # 19 题 v0.2 口语化 + 澄清评测
├─ eval_answers.py                 # v0.3 回答层 15 题评测
├─ eval_colloquial_cases.json      # 19 题及参考 SQL / 预期行为
├─ run_sql.py                     # 执行单个 .sql 文件
├─ user_test_app.py               # 用户测试控制台（v0.1 vs v0.2）
├─ hello_llm.py                   # 第一次 LLM API 连通性测试
├─ requirements.txt
├─ .env.example                   # 环境变量模板（不含真实 Key）
├─ .gitignore
├─ README.md
├─ sql/                           # 6 条手写 SQL：时段、区域、成交、取消率、车型/区域均价
├─ data/                          # rides.csv；rides.db（本地生成，不提交 Git）
├─ docs/
│  ├─ PRD_v0.1.md                 # 产品需求文档
│  ├─ interview_project_story.md  # 面试讲述稿
│  ├─ eval_colloquial_report.md    # 口语化评测对比报告
│  ├─ user_test_plan_v0.2.md       # 用户任务测试方案
│  ├─ real_data_pilot.md           # 真实数据源调研记录
│  ├─ day1_notes.md               # Day 1 学习复盘
│  ├─ eval_results_latest.json     # 12 条基础评测明细
│  ├─ eval_colloquial_baseline.json
│  ├─ eval_colloquial_v2.json
│  ├─ eval_colloquial_v0_original.json
│  ├─ eval_retrieval_report.md
│  ├─ eval_retrieval_v1.json
│  ├─ eval_colloquial_v2_no_retrieval.json
│  ├─ eval_colloquial_v2_rag_v04.json
│  ├─ agent_example_response.json
│  ├─ v0.4_release_notes.md
│  ├─ v0.5_release_notes.md
│  ├─ v0.5_agent_teaching.md
│  ├─ v0.6_release_notes.md
│  ├─ v0.6_agent_teaching.md
│  ├─ v0.7_release_notes.md
│  ├─ question_library.md
│  ├─ v0.7_workbench_release_notes.md
│  ├─ eval_agent_report.md / eval_agent_v06.json
│  ├─ eval_agent_report_v07.md / eval_agent_v07.json
│  ├─ eval_rag_report_v07.md / eval_rag_v07.json
│  ├─ eval_claim_audit_report_v07.md / eval_claim_audit_v07.json
│  ├─ v0.7_rag_claim_audit.md
│  ├─ v0.7_engineering_delivery.md
│  ├─ interview_project_story_v07.md
│  ├─ resume_bullets_v07.md
│  ├─ eval_agent_v07_iteration.md
│  ├─ v0.7_statistics.md
│  ├─ eval_agent_v07_baseline.json / eval_agent_report_v07_baseline.md
│  ├─ eval_knowledge_report.md / eval_knowledge_v06.json
│  ├─ agent_workflow.mmd
│  ├─ openapi_v0.6.json
│  ├─ openapi_v0.7.json
│  └─ openapi_v0.5.json
├─ real_taxi/                      # 真实哈尔滨出租车试点（独立）
│  ├─ app.py                       # 真实数据 Streamlit 页面
│  ├─ assistant.py                 # 真实数据问答
│  ├─ load_real_taxi.py            # 本地聚合表 → SQLite
│  ├─ prompts/real_taxi_v1.txt     # 真实数据提示词
│  ├─ eval_cases.json / eval_real.py / EVAL_REPORT.md
│  └─ data/                        # 本地数据；已在 .gitignore 排除
└─ .venv/                         # 本地虚拟环境，不提交 Git
```

## 安全设计

- `.env`、`.venv/`、`.db`、缓存均在 `.gitignore` 中；
- 请求日志仅写本地 `logs/requests.jsonl`（`logs/` 已忽略）；feedback 仅写本地 SQLite；
- 模型生成的 SQL 必须是单条 `SELECT`（或 `WITH ... SELECT`）；拒绝分号多语句与写操作关键词；
- SQLite 使用 `mode=ro` 只读连接，最多返回 100 行；
- `.env` 只存于本地，不展示、不提交。

## 已知限制与下一步

- 仅支持单表、模拟数据；v0.7 有指标卡检索 + Hybrid（BGE/FAISS + TF-IDF + feature rerank）+ 单 Agent + 句级 claim 审计，不是多智能体、向量数据库服务或生产级 MCP 平台；v0.7 工作台是本地 Streamlit 单机应用，不是生产系统；
- 多轮记忆保存在本地 SQLite（最近 3 轮）；没有跨设备同步/用户画像/长期知识沉淀；SSE 是步骤级事件，不是 token 级流；
- Docker v0.7 已在本机重建并实测 `docker compose up -d`：api/ui 均 healthy、容器内 smoke 20/20、`/ready` 200；容器内只预热 BGE 小模型、未缓存 cross-encoder（auto 走 hybrid + feature rerank）；默认使用 `docker.1ms.run` 基础镜像、清华 apt 与 pip 源（Docker Hub 直连在此网络超时）；BGE 模型已在构建阶段预热成功，换机器若无模型缓存会自动用 lexical fallback；
- Agent 默认 6 步/8 次工具调用；模型偶尔会少于预期地调用工具，已有“必须检索+至少一条只读 SQL”的提醒/强制兜底；数字核验只标记未在 SQL 结果中出现的数字，不会自动改写答案；
- 指标卡检索是 19 条同源手工回归集（不是独立基准；v0.4 快照 Top-1 16/19、Top-3 19/19）；SOP 检索是 12 条文档级 + 18 条 chunk 级同源回归集（hybrid chunk Top-1 18/18，但权重是在该集校准的）；
- 已有 12 条基础评测 + 19 条口语化/歧义评测，样本仍小；Q1 后的 C16/C18 行为变化已单独记录，历史 19 题快照不能与当前新口径直接混算；
- 可追溯历史预试仍只有 P1 12 条 + Q1 12 条（2 位匿名参与者，24 条记录），不是完整用户研究；v0.7 应用内匿名测评进行中（截至 2026-12-30 约 8 人开始 / 4 人提交，样本仍小）；
- 只有临时 NPort 公网链接，不是生产部署；API 只绑本机，没有鉴权、限流、租户权限与 HA；feedback/请求日志为本地文件，不是生产监控；
- 下一步：继续收集 v0.7 应用内测评（`?test=1` / `?admin=1`），对 8 条弱引用做语义/人工抽检，再考虑 token 级流式或生产部署。

## 声明

本项目不是真实生产系统。网约车相关字段、区域名、价格与所有统计结果均为合成数据，仅用于学习数据分析和 AI 产品实践。
