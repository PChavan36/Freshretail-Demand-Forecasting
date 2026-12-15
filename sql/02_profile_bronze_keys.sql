-- #1. Check total rows, date range, and verify if (dt, store_id, product_id) is 100% unique
SELECT
    COUNT(*) AS total_rows,
    COUNT(DISTINCT (dt, store_id, product_id)) AS unique_grain_rows,
    COUNT(DISTINCT city_id) AS cities,
    COUNT(DISTINCT store_id) AS stores,
    COUNT(DISTINCT product_id) AS products,
    MIN(dt) AS start_date,
    MAX(dt) AS end_date,
    COUNT(DISTINCT dt) AS total_days
FROM data_lake.freshretail_raw;
 
-- 2. Verify Dimension Table uniqueness (1-to-1 mappings)
SELECT
    (SELECT COUNT(*) FROM (SELECT DISTINCT store_id, city_id FROM data_lake.freshretail_raw) s) AS store_city_pairs,
    (SELECT COUNT(*) FROM (SELECT DISTINCT product_id, management_group_id, first_category_id, second_category_id, third_category_id FROM data_lake.freshretail_raw) p) AS product_cat_pairs,
    (SELECT COUNT(*) FROM (SELECT DISTINCT dt, store_id, precpt, avg_temperature, avg_humidity, avg_wind_level FROM data_lake.freshretail_raw) w) AS store_day_weather_rows,
    (SELECT COUNT(*) FROM (SELECT DISTINCT dt, city_id FROM data_lake.freshretail_raw) d) AS unique_city_days,
	(SELECT COUNT(*) FROM (SELECT DISTINCT dt, store_id FROM data_lake.freshretail_raw) d) AS unique_store_days,
	(SELECT COUNT(*) FROM (SELECT DISTINCT dt, holiday_flag FROM data_lake.freshretail_raw) d) AS unique_holiday_days;