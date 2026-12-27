-- 问题：不同天气下的订单量和取消率。
SELECT
    weather,
    COUNT(*) AS total_orders,
    ROUND(AVG(is_cancelled) * 100, 2) AS cancel_rate_pct
FROM rides
GROUP BY weather
ORDER BY cancel_rate_pct DESC;