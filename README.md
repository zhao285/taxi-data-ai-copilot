# 网约车运营数据 AI 分析助手（模拟数据）

> **个人学习项目：全部数据由 Python 程序生成，不代表任何真实城市、平台或企业。**
>
> 输入中文问题 → LLM 生成 SQLite 查询 → 只读执行 → 展示表格/指标卡/柱状图 → 用评测集和标准答案对照。

## 项目简介

这是一个面向网约车运营场景的 AI 数据分析 Demo。项目用模拟网约车订单数据验证一条完整链路：

- 用户用自然语言提问，例如「各车型的平均成交价分别是多少？」
- LLM 根据表结构和指标口径生成一条 SQL；
- 程序校验 SQL（只允许单条 SELECT，拒绝写操作），使用只读 SQLite 连接执行；
- 页面用表格、单行指标卡或多类别柱状图展示结果；
- 用 12 个问题、期望答案和参考 SQL 做自动初筛评测。

**当前阶段：可运行的本地 MVP。尚未接入 RAG/Agent，也没有部署到公网。**

## 已实现的功能

- 生成 5,000 行 × 14 列、可复现的模拟网约车运营数据；
- 将 CSV 导入 SQLite `rides` 表；
- 手写 6 条 SQL，覆盖筛选、分组、聚合、排序和口径对比；
- 调用 OpenAI 兼容的大模型 API，把中文问题转为 SQL；
- SQL 安全校验 + 只读连接 + 最多返回 100 行；
- Streamlit 页面：示例问题、自然语言输入、展示模型 SQL、表格、单值指标卡、多类别柱状图、数据字典展开查看；
- 12 条 Text-to-SQL 评测：自动初筛 12/12 通过，且人工检查生成 SQL 语义正确。

## 技术栈

- Python 3.13、pandas 3.1.2
- SQLite（Python 内置 `sqlite3`）
- openai SDK（DeepSeek 的 OpenAI 兼容接口）
- python-dotenv
- Streamlit 1.69
- Git（版本管理）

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

### 命令行方式

不打开网页也可以让模型生成并执行 SQL：

```powershell
python generate_sql.py "哪个小时的订单量最高？"
python generate_sql.py "不同天气的订单取消率分别是多少？"
```

### 运行评测

```powershell
python eval_sql.py
```

评测结果和每题生成的 SQL 保存到 `docs/eval_results_latest.json`。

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
- 后续计划扩充到 30 条并补充歧义、多步计算和失败案例。

## 项目结构

```text
taxi-data-ai-copilot/
├─ app.py                         # Streamlit 演示页面
├─ generate_data.py               # 生成可复现模拟数据
├─ load_to_sqlite.py              # CSV → SQLite
├─ generate_sql.py                # 中文问题 → LLM → SQL 校验/执行
├─ eval_sql.py                    # 12 条评测脚本
├─ eval_cases.json                # 问题、期望答案、参考 SQL
├─ run_sql.py                     # 执行单个 .sql 文件
├─ hello_llm.py                   # 第一次 LLM API 连通性测试
├─ requirements.txt
├─ .env.example                   # 环境变量模板（不含真实 Key）
├─ .gitignore
├─ README.md
├─ sql/                           # 6 条手写 SQL：时段、区域、成交、取消率、车型/区域均价
├─ data/                          # rides.csv；rides.db（本地生成，不提交 Git）
├─ docs/
│  ├─ day1_notes.md               # Day 1 学习复盘
│  └─ eval_results_latest.json     # 最近评测明细
└─ .venv/                         # 本地虚拟环境，不提交 Git
```

## 安全设计

- `.env`、`.venv/`、`.db`、缓存均在 `.gitignore` 中；
- 模型生成的 SQL 必须是单条 `SELECT`；拒绝分号多语句与写操作关键词；
- SQLite 使用 `mode=ro` 只读连接，最多返回 100 行；
- `.env` 只存于本地，不展示、不提交。

## 已知限制与下一步

- 仅支持单表、模拟数据；尚未引入 RAG/Agent；
- 评测集 12 条偏基础，需要扩充到 30 条以上，覆盖歧义问题、多步计算和边界条件；
- 还没有公网部署/用户权限系统；当前是本地作品；
- 下一步：补充评测、截取界面截图或录 3 分钟演示视频、写 PRD，并把真实完成后的项目描述更新到简历。

## 声明

本项目不是真实生产系统。网约车相关字段、区域名、价格与所有统计结果均为合成数据，仅用于学习数据分析和 AI 产品实践。
