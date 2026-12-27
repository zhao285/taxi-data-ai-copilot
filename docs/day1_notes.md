# Day 1 学习复盘（2026-12-26）

> 项目：某市网约车运营数据 AI 分析助手（**全部使用模拟数据**）。
> 目前已经完成：数据生成、SQLite 入库、基础 SQL 查询。尚未接入 LLM。

## 一、今天实际完成的事

1. 安装 Git for Windows（`git version 2.56.1.windows.2`），确认 Python 3.13.1。
2. 创建项目文件夹 `C:\Users\28959\Documents\taxi-data-ai-copilot`，建立 `.venv` 虚拟环境。
3. 安装并确认：pandas 3.1.2、openai、python-dotenv、streamlit。
4. 编写并运行 `generate_data.py`，生成 `data/rides.csv`：
   - **5000 行 × 14 列**，随机种子 42，可复现；
   - 时间范围 2026-01-01 至 2026-03-31；
   - 字段：order_id、order_time、hour、region、distance_km、duration_min、price、car_type、driver_type、weather、road_ice、is_weekend、is_holiday、is_cancelled；
   - 所有数据都是程序生成的**模拟数据**，不代表真实城市或平台；
   - 取消订单的 price、duration_min 为空，成交订单口径是 `is_cancelled = 0`。
5. 编写 `load_to_sqlite.py`，把 CSV 导入 SQLite：`data/rides.db` 的 `rides` 表，共 5000 行。
6. 编写 `run_sql.py`，用 Python 执行 `.sql` 文件并打印结果。
7. 自己写了并运行了基础 SQL：
   - `01_top_hours.sql`：订单量最高的 5 个小时；
   - `02_top_regions.sql`：各区域订单量前 5；
   - `03_completed_by_region.sql`：过滤取消订单后，各区域成交订单量前 5；
   - `04_cancel_rate_by_weather.sql`：不同天气的订单量与取消率。

## 二、已跑出的结果（模拟数据，仅用于练习）

### 1. 订单量最高的 5 个小时

| hour | order_count |
|---:|---:|
| 18 | 447 |
| 19 | 408 |
| 17 | 380 |
| 20 | 380 |
| 16 | 333 |

### 2. 各区域全部订单量（前 5）

| region | order_count |
|---|---:|
| 老城区 | 1120 |
| 高新区 | 1073 |
| 大学城 | 791 |
| 火车站 | 777 |
| 机场 | 522 |

### 3. 各区域成交订单量（排除取消订单，前 5）

| region | completed_orders |
|---|---:|
| 老城区 | 1037 |
| 高新区 | 986 |
| 大学城 | 737 |
| 火车站 | 718 |
| 机场 | 475 |

> 对比第 2、3 张表：口径不同，数字不同。计算成交单量时必须先 `WHERE is_cancelled = 0`。

### 4. 不同天气的订单量与取消率

| weather | total_orders | cancel_rate_pct |
|---|---:|---:|
| 雪 | 217 | 19.35 |
| 雨 | 1048 | 8.49 |
| 多云 | 1054 | 7.50 |
| 晴 | 2681 | 6.42 |

> 这只是模拟数据里的相关关系，不能直接当真实城市结论，更不能直接说因果。

## 三、今天学到的 SQL

```text
SELECT    要显示哪些列
FROM      从哪张表
WHERE     过滤行（如 is_cancelled = 0）
GROUP BY  按哪一列分组
ORDER BY  按什么排序（DESC 降序）
LIMIT     只显示前 N 行
```

- 聚合函数：`COUNT(*)` 数行数、`AVG(price)` 求平均、`ROUND(AVG(price), 2)` 保留两位小数；
- `AS` 给列起别名，例如 `COUNT(*) AS order_count`；
- `WHERE is_cancelled = 0`：只看成交订单；
- `AVG(is_cancelled) * 100`：因为 0/1 的平均值就是取消比例；
- 注意：`WHERE` 在 `GROUP BY` 之前，先过滤，再分组统计。

## 四、面试时怎么讲（30 秒版）

> 我最近在按技术型产品经理的路线补 Python 和 SQL。我用 Python + Pandas 生成了 5000 条模拟网约车运营数据，里面有 14 个字段，包括时段、区域、车型、司机类型、距离、价格、天气、道路结冰、是否取消等，导入 SQLite 后用 SQL 做了订单量、成交量和取消率分析。比如模拟数据里，18 点订单量最高，是 447 单；雪天取消率是 19.35%，晴天是 6.42%。我掌握了 SELECT、WHERE、GROUP BY、ORDER BY、LIMIT 以及 COUNT、AVG 这些基础操作，也理解了要先统一口径，比如算成交均价就要过滤取消订单。这个项目的数据是模拟的，下一步是接入 LLM，把中文问题自动转成 SQL，并做评测集验证。

## 五、面试时怎么讲（1~2 分钟版）

> 我想往技术型产品经理方向发展，所以最近从零搭了一个小项目，叫“网约车运营数据 AI 分析助手”。项目目前用模拟数据，先用 Python 的随机种子生成 5000 条订单，字段覆盖了时段、区域、距离、价格、车型、司机类型、天气、道路结冰、是否周末/节假日、是否取消，这样可以控制数据规模，也方便对 SQL 结果做验证。
>
> 数据生成后，我用 Pandas 导入 SQLite，用 SQL 做了几个业务问题：订单量最高的时段是 18 点、19 点、17 点和 20 点；全部订单按区域看老城区最多，排除取消订单后仍然是老城区最多，但数量从 1120 降到 1037；不同天气里雪天的取消率最高，19.35%，晴天是 6.42%。在这个过程中我特别注意口径：取消订单的 price 和 duration_min 为空，所以算成交均价一定要先过滤 `is_cancelled = 0`。
>
> 我现在能独立写 SELECT、WHERE、GROUP BY、ORDER BY、LIMIT，以及 COUNT、AVG、ROUND。接下来我会把问题、表结构和指标口径交给 LLM，让它自动生成 SQL，再做一张评测集，看它生成得对不对。目前还没有接入 LLM，所以我不会把它说成已经完成的 AI 产品。

## 六、可能的追问

- **为什么用模拟数据？** 因为我想先验证“自然语言 → SQL → 查询 → 结果”的完整流程，模拟数据可以复现、可以提前知道标准答案，也方便做评测；后面有合适数据再换真实公开数据。
- **为什么用 SQLite，不是 MySQL？** 我现在做的是本地学习 MVP，SQLite 是 Python 自带的，不用部署数据库服务；基础 SQL 语法和 MySQL 通用，后面需要可以迁移。
- **你怎么保证结论不是瞎说的？** 先定义口径（成交订单 `is_cancelled=0`），再用 SQL 查数；区域和车型比较时还要看平均距离等混杂因素，不能看到相关就下因果结论。
- **你现在还算会 AI 产品吗？** 诚实回答：目前只完成了数据准备和 SQL 分析，LLM 接入、评测还没做；我下一步会做，不会把还没做的说成已经完成。

## 七、下一步（明天）

- 继续 `05_car_type_price.sql` 和 `06_region_avg_price.sql`（如果今天还没运行）；
- 然后准备一个 LLM API Key，接入模型，让中文问题自动生成 SQL；
- 先做评测集，再考虑界面和 Agent。
