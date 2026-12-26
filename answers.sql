-- Zippto Night Owl: 12 answer queries (DuckDB SQL)
-- Run from repository root AFTER: python src/build_analysis.py
-- The pipeline creates the cleaned CSVs used below.

-- Q01. Delivered orders after cleaning, all 16 weeks.
SELECT COUNT(*) AS delivered_orders_all_16_weeks
FROM read_csv_auto('data/processed/delivered_orders_all_16_weeks.csv');

-- Q02. Net GMV by city since launch, ranked descending.
SELECT city_clean AS city,
       SUM(gmv) AS delivered_gmv,
       SUM(refund_gmv) AS refund_gmv_negative,
       SUM(net_gmv) AS net_gmv
FROM read_csv_auto('data/processed/launch_delivered_orders.csv')
GROUP BY 1
ORDER BY net_gmv DESC;

-- Q03. Night share of delivered orders since launch. Night is [00:00, 04:00) IST.
SELECT
  SUM(CASE WHEN hour BETWEEN 0 AND 3 THEN 1 ELSE 0 END) AS night_orders,
  COUNT(*) AS delivered_orders_since_launch,
  100.0 * SUM(CASE WHEN hour BETWEEN 0 AND 3 THEN 1 ELSE 0 END) / COUNT(*) AS night_share_pct
FROM read_csv_auto('data/processed/launch_delivered_orders.csv');

-- Q04. Mean gross order value (GMV) for night and day.
SELECT hour_band,
       COUNT(*) AS orders,
       AVG(gmv) AS average_order_value_gmv
FROM read_csv_auto('data/processed/launch_delivered_orders.csv')
GROUP BY hour_band
ORDER BY CASE hour_band WHEN 'Night' THEN 1 ELSE 2 END;

-- Q05. On-time rate (delivered_minutes <= promised_minutes).
SELECT hour_band,
       COUNT(*) AS orders,
       100.0 * AVG(CASE WHEN delivered_minutes <= promised_minutes THEN 1.0 ELSE 0.0 END) AS on_time_pct
FROM read_csv_auto('data/processed/launch_delivered_orders.csv')
GROUP BY hour_band;

-- Q06. Fully loaded contribution margin/order by hour band.
-- Includes one fixed night-store charge per enabled store per calendar night,
-- even when a store-night has zero orders. The cost calendar comes from the
-- full store_night_costs table, not only store-nights with orders.
WITH orders AS (
  SELECT * FROM read_csv_auto('data/processed/launch_delivered_orders.csv')
), fixed_cost AS (
  SELECT SUM(store_cost) AS all_night_store_cost
  FROM read_csv_auto('data/processed/store_night_costs.csv')
), band AS (
  SELECT hour_band, COUNT(*) AS orders,
         SUM(net_revenue) AS net_revenue_after_discounts,
         SUM(rider_cost) AS rider_cost,
         SUM(packaging_cost) AS packaging_cost,
         SUM(variable_cm) AS variable_cm
  FROM orders GROUP BY hour_band
)
SELECT b.hour_band, b.orders, b.net_revenue_after_discounts,
       b.rider_cost, b.packaging_cost,
       CASE WHEN b.hour_band='Night' THEN f.all_night_store_cost ELSE 0 END AS night_store_cost,
       (b.variable_cm - CASE WHEN b.hour_band='Night' THEN f.all_night_store_cost ELSE 0 END) AS total_contribution_margin,
       (b.variable_cm - CASE WHEN b.hour_band='Night' THEN f.all_night_store_cost ELSE 0 END) / b.orders AS contribution_margin_per_order
FROM band b CROSS JOIN fixed_cost f;

-- Q07. City with the most negative fully-loaded contribution margin/night order.
WITH night_orders AS (
  SELECT city_clean AS city, COUNT(*) AS orders, SUM(variable_cm) AS variable_cm
  FROM read_csv_auto('data/processed/launch_delivered_orders.csv')
  WHERE hour_band='Night'
  GROUP BY 1
), city_fixed AS (
  SELECT city, SUM(store_cost) AS night_store_cost
  FROM read_csv_auto('data/processed/store_night_costs.csv')
  GROUP BY 1
)
SELECT n.city, n.orders, c.night_store_cost,
       (n.variable_cm-c.night_store_cost) AS total_cm,
       (n.variable_cm-c.night_store_cost)/n.orders AS cm_per_night_order
FROM night_orders n JOIN city_fixed c USING(city)
ORDER BY cm_per_night_order ASC;

-- Q08. Night repeat rate: among customers with >=1 night order, share with >=2.
WITH customer_nights AS (
  SELECT customer_id, COUNT(*) AS night_orders
  FROM read_csv_auto('data/processed/launch_delivered_orders.csv')
  WHERE hour_band='Night'
  GROUP BY customer_id
)
SELECT SUM(CASE WHEN night_orders>=2 THEN 1 ELSE 0 END) AS repeat_night_customers,
       COUNT(*) AS customers_with_night_order,
       100.0 * SUM(CASE WHEN night_orders>=2 THEN 1 ELSE 0 END)/COUNT(*) AS night_repeat_rate_pct
FROM customer_nights;

-- Q09. Refunded GMV as a share of gross GMV, using linked negative refund rows.
SELECT hour_band,
       SUM(gmv) AS delivered_gmv,
       SUM(refund_gmv) AS refund_gmv_negative,
       100.0 * -SUM(refund_gmv)/SUM(gmv) AS refund_rate_pct
FROM read_csv_auto('data/processed/launch_delivered_orders.csv')
GROUP BY hour_band;

-- Q10. Duplicate extra raw order rows removed (rows beyond one per order_id).
SELECT COUNT(*) - COUNT(DISTINCT order_id) AS duplicate_extra_rows_removed
FROM read_csv_auto('data/raw/extracted/orders.csv');

-- Q11. Raw rows with timestamp explicitly stamped UTC (Z or +00:00).
SELECT COUNT(*) AS raw_utc_stamped_rows
FROM read_csv_auto('data/raw/extracted/orders.csv')
WHERE regexp_matches(created_at, '(Z|[+]00:00)$');

-- Q12. Night orders per assigned user and treatment lift.
-- Left join preserves users with zero night orders in the denominator.
WITH assigned AS (
  SELECT customer_id, experiment_group
  FROM read_csv_auto('data/processed/experiment_assignment_clean.csv')
), night_counts AS (
  SELECT customer_id, COUNT(*) AS night_orders
  FROM read_csv_auto('data/processed/launch_delivered_orders.csv')
  WHERE hour_band='Night'
  GROUP BY customer_id
), user_level AS (
  SELECT a.customer_id, a.experiment_group, COALESCE(n.night_orders,0) AS night_orders
  FROM assigned a LEFT JOIN night_counts n USING(customer_id)
), group_summary AS (
  SELECT experiment_group, COUNT(*) AS assigned_users,
         SUM(night_orders) AS night_orders,
         AVG(night_orders) AS night_orders_per_assigned_user
  FROM user_level GROUP BY experiment_group
)
SELECT *,
       100.0 * (
         MAX(CASE WHEN experiment_group='free_delivery' THEN night_orders_per_assigned_user END) OVER () /
         MAX(CASE WHEN experiment_group='control' THEN night_orders_per_assigned_user END) OVER () - 1
       ) AS free_delivery_lift_pct
FROM group_summary;
