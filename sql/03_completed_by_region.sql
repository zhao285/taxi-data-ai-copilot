-- 问题：哪个区域的成交订单最多？排除已取消订单。
SELECT
    region,
    COUNT(*) AS completed_orders
FROM rides
WHERE is_cancelled = 0
GROUP BY region
ORDER BY completed_orders DESC, region ASC
LIMIT 5;