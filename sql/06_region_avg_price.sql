-- 问题：不同区域的平均成交价和平均距离是多少？
SELECT
    region,
    COUNT(*) AS completed_orders,
    ROUND(AVG(price), 2) AS avg_price,
    ROUND(AVG(distance_km), 2) AS avg_distance_km
FROM rides
WHERE is_cancelled = 0
GROUP BY region
ORDER BY avg_price DESC;