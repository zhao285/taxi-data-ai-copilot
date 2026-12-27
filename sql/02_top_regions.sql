-- 问题：哪个区域的订单量最高？取前 5 名。
SELECT
    region,
    COUNT(*) AS order_count
FROM rides
GROUP BY region
ORDER BY order_count DESC, region ASC
LIMIT 5;