-- 问题：一天中哪些小时的订单量最高？取前 5 名。
-- COUNT(*) 表示“这一小时有多少行订单”；GROUP BY hour 表示按小时分组。
SELECT
    hour,
    COUNT(*) AS order_count
FROM rides
GROUP BY hour
ORDER BY order_count DESC, hour ASC
LIMIT 5;
