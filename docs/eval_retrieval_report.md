# 指标检索评测（v0.4）

运行时间：2026-12-28T20:55:46

- 方法：TF-IDF char n-grams (2-4) + cosine similarity + small boundary-rule boost
- 样本：19 条（与 19 条口语化评测同源，手工标注可接受指标卡）
- 主指标 Top-1：**16/19**
- 任一可接受指标进入 Top-3：**19/19**
- MRR（首个可接受卡片）：**1.0**

> 说明：这是内部回归集，不是独立基准；检索器用于把指标卡注入 SQL Prompt，不做任何数据值或答案的检索。

| ID | 问题 | 期望主指标卡 | Top-3 检索结果 | Top-3 命中 |
|---|---|---|---|---|
| C01 | 晚上一般几点打车的人最多？ | hour_pattern | hour_pattern (0.196)<br>order_volume (0.008)<br>driver_type_analysis (0.006) | ✅ |
| C02 | 下雨天平均一单要多少钱？ | avg_price | avg_price (0.184)<br>avg_distance (0.054)<br>weather_ice_analysis (0.038) | ✅ |
| C03 | 专车平均一单比快车贵多少钱？ | avg_price | avg_price (0.183)<br>car_type_analysis (0.108)<br>avg_distance (0.072) | ✅ |
| C04 | 路面结冰的时候，订单的取消率是多少？ | cancel_rate | weather_ice_analysis (0.132)<br>cancel_rate (0.050)<br>avg_duration (0.035) | ✅ |
| C05 | 哪种司机接的单子最多？ | driver_type_analysis | driver_type_analysis (0.162)<br>order_volume (0.044)<br>car_type_analysis (0.017) | ✅ |
| C06 | 周六和周日哪天单子更多？ | weekend_holiday_analysis | weekend_holiday_analysis (0.221)<br>order_volume (0.012) | ✅ |
| C07 | 一天里单子最少的是几点？ | hour_pattern | hour_pattern (0.105)<br>order_volume (0.046)<br>weekend_holiday_analysis (0.014) | ✅ |
| C08 | 机场那儿的单子平均一单多少钱？ | avg_price | avg_price (0.177)<br>avg_distance (0.113)<br>region_analysis (0.026) | ✅ |
| C09 | 下雪天取消率是多少？ | cancel_rate | cancel_rate (0.131)<br>weather_ice_analysis (0.095)<br>car_type_analysis (0.018) | ✅ |
| C10 | 快车的成交订单平均里程是多少？ | avg_distance | avg_distance (0.190)<br>completed_orders (0.114)<br>car_type_analysis (0.086) | ✅ |
| C11 | 周末和工作日比，平均每天哪个单量更多？ | weekend_holiday_analysis | weekend_holiday_analysis (0.199)<br>region_analysis (0.014)<br>order_volume (0.013) | ✅ |
| C12 | 下雨天比晴天取消率高多少个百分点？ | cancel_rate | weather_ice_analysis (0.190)<br>cancel_rate (0.123)<br>car_type_analysis (0.009) | ✅ |
| C13 | 订单量排名前三的区域是哪些？ | region_analysis | region_analysis (0.176)<br>order_volume (0.054)<br>completed_orders (0.027) | ✅ |
| C14 | 哪个小时的订单取消率最高？ | cancel_rate | hour_pattern (0.085)<br>cancel_rate (0.071)<br>weather_ice_analysis (0.030) | ✅ |
| C15 | 接单最多的司机类型，他们的平均成交价是多少？ | driver_type_analysis | driver_type_analysis (0.212)<br>avg_price (0.089)<br>order_volume (0.058) | ✅ |
| C16 | 最近订单是不是变少了？ | time_comparison | time_comparison (0.110)<br>weather_ice_analysis (0.021)<br>weekend_holiday_analysis (0.008) | ✅ |
| C17 | 昨天哪个时段订单最多？ | data_scope | data_scope (0.176)<br>hour_pattern (0.089)<br>driver_type_analysis (0.056) | ✅ |
| C18 | 帮我提升机场单的收入，应该怎么做？ | advice_boundary | advice_boundary (0.314)<br>region_analysis (0.020)<br>avg_duration (0.012) | ✅ |
| C19 | 哈尔滨现在的网约车市场怎么样？ | data_scope | data_scope (0.348)<br>advice_boundary (0.023) | ✅ |

口径：Top-1 是否等于主指标卡；Top-3 是否至少命中一张可接受卡。
