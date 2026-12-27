-- 问题：不同车型的成交订单量、平均成交价、平均距离分别是多少？
SELECT
    car_type,
    COUNT(*) AS completed_orders,
    ROUND(AVG(price), 2) AS avg_price,
    ROUND(AVG(distance_km), 2) AS avg_distance_km
FROM rides
WHERE is_cancelled = 0
GROUP BY car_type
ORDER BY avg_price DESC;