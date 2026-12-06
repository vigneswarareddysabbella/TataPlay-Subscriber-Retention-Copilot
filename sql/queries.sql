-- Q1 Revenue by plan
SELECT p.plan_name, ROUND(SUM(r.amount_inr),0) AS total_revenue_inr,
       ROUND(AVG(r.amount_inr),2) AS avg_recharge_inr,
       COUNT(DISTINCT r.subscriber_id) AS subscribers
FROM recharges r JOIN subscribers s USING(subscriber_id) JOIN plans p USING(plan_id)
WHERE LOWER(r.status)='success' GROUP BY p.plan_name ORDER BY total_revenue_inr DESC;

-- Q2 Subscribers without a successful recharge
SELECT s.subscriber_id,s.tenure_months FROM subscribers s LEFT JOIN recharges r
 ON s.subscriber_id=r.subscriber_id AND LOWER(r.status)='success'
WHERE r.recharge_id IS NULL;

-- Q3 Per-city recharge ranking
WITH totals AS (SELECT s.city,s.subscriber_id,SUM(r.amount_inr) AS total_inr
 FROM subscribers s JOIN recharges r USING(subscriber_id)
 WHERE LOWER(r.status)='success' GROUP BY s.city,s.subscriber_id)
SELECT city,subscriber_id,total_inr,RANK() OVER(PARTITION BY city ORDER BY total_inr DESC) AS rank_num,
 DENSE_RANK() OVER(PARTITION BY city ORDER BY total_inr DESC) AS dense_rank_num,
 ROW_NUMBER() OVER(PARTITION BY city ORDER BY total_inr DESC,subscriber_id) AS row_num
FROM totals;

-- Q4 Running total for TP00010
SELECT subscriber_id,recharge_date,recharge_id,amount_inr,
 SUM(amount_inr) OVER(ORDER BY recharge_date,recharge_id ROWS UNBOUNDED PRECEDING) AS running_total
FROM recharges WHERE subscriber_id='TP00010' AND LOWER(status)='success'
ORDER BY recharge_date,recharge_id;
