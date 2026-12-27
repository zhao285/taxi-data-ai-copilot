# 真实数据试点：哈尔滨出租车 2015（5 天）

> **这是独立的真实出租车数据试点，不是网约车订单数据，也不是当前官方统计。**
> 原来的模拟网约车项目（`app.py`、`data/rides.db`）保持不变。

## 来源与限制

- 原始公开数据：Harbin taxi GPS trajectory dataset，2015-01-03 至 2015-01-07（5 天），约 13,000 辆出租车、1,199,531 trips。
- 数据说明：https://github.com/ChenXu02/ProbETA
- 本次使用的衍生聚合表来自：https://github.com/ManliSHI/Traffic-Data-Middleground
- 许可提醒：第三方仓库写“仅供学习交流使用”，原始数据许可未看到明确许可。**数据只用于本地学习，不提交原始/衍生数据到 GitHub，不把它重新分发。**
- 这是巡游出租车 GPS 衍生聚合数据，**不是网约车订单**；距今约 11 年。

## 本地数据表（`data/real_taxi.db`，不提交 Git）

| 表 | 行数 | 用途 |
|---|---:|---|
| `daily_overview` | 5 | 每日：活跃车辆、总单、总距离、车速、最高小时等 |
| `hourly_trend` | 120 | 每天每小时：订单量、车辆数、距离、时长、平均速度、时段类型等 |
| `time_period_summary` | 25 | 每天 × 时段类型的汇总：单量、平均距离/时长/车速等 |
| `trip_structure` | 180 | 每天 × 距离/时长/速度等级的订单量和占比 |
| `peak_windows` | 15 | 每天订单量前 3 的小时 |

日期范围：2015-01-03 至 2015-01-07。  
一致性检查：`daily_overview.total_trip_cnt` 合计 = `hourly_trend.trip_cnt` 合计 = **1,199,531**。

## 常用字段值

- `time_period_type`: daytime（白天）、morning_peak（早高峰）、evening_peak（晚高峰）、night（夜间）、shoulder（过渡时段）
- `trip_distance_level` / `trip_duration_level`: short / medium / long / extra_long
- `trip_speed_level`: slow / normal / fast / very_fast
- `trip_ratio_in_day`、`trip_share_in_day`、`trip_ratio` 都是 0–1 的小数比例，转换成百分比要乘 100。

## 实际跑出的例子（来自 5 个衍生聚合表）

- 五天合计订单量：**1,199,531**；
- 日订单量：152,553 / 245,865 / 282,894 / 266,618 / 251,601（2015-01-03 至 2015-01-07）；
- 五天合并后最高小时：15 点，74,855 单；16 点 74,416，17 点 73,918；
- 1 月 6 日最高小时是 8 点，其他几天为 15 点或 17 点，说明“几点最忙”要带时间范围；
- 时段类型总单量：daytime 502,303；evening_peak 192,737；morning_peak 188,726；night 178,933；shoulder 136,832。

## 运行

```powershell
cd C:\Users\28959\Documents\taxi-data-ai-copilot
.\.venv\Scripts\Activate.ps1
python real_taxi\load_real_taxi.py
```

## 尚未完成

- 真实数据版界面（目前可用 Python 调用 `real_taxi.assistant.ask_real_taxi` 和 `real_taxi.eval_real` 跑评测）；
- 尚未做真实用户测试；
- 是否正式作为作品集主数据（需要用户确认接受“出租车而非网约车”）。

## 已完成：真实数据问答评测

`real_taxi/prompts/real_taxi_v1.txt` 是针对这 5 张真实聚合表的提示词；`real_taxi/eval_cases.json` 有 22 道题（15 道可回答 + 7 道边界），`python real_taxi\eval_real.py` 可复现：

- 可回答题自动初筛：15 / 15；
- 应澄清/越界题：7 / 7 输出 CLARIFY；
- 误澄清 0，边界题误执行 SQL 0；
- 平均单题 API 耗时 1.19 秒，22 题共 48,700 tokens。

这仍是小样本、单模型、单次运行的试点结果，不能外推到真实业务准确率。详见 `real_taxi/EVAL_REPORT.md`。
