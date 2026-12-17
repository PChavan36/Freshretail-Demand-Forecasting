-- Gold Layer ML Feature Table : Data_Warehouse
-- To Build an ML-ready feature table combining star schema dimensions

DROP TABLE IF EXISTS data_warehouse.ml_demand_features;

CREATE TABLE data_warehouse.ml_demand_features as
WITH base_series as (
SELECT
	f.Date_dt,
	f.store_id,
	s.city_id,
	f.product_id,
	p.management_group_id,
	p.first_category_id,
	p.second_category_id,
	p.third_category_id,
	f.sale_amount,
	f.stockout_hour_cnt,
	f.discount,
	f.activity_flag,
	
	EXTRACT(ISODOW FROM f.Date_dt)::SMALLINT AS isodow,
	CASE WHEN EXTRACT(ISODOW from f.Date_dt) >= 6 then 1 else 0 end::smallint as is_weekend,
	EXTRACT(DAY from f.Date_dt)::smallint as Monthnum,
	
	c.holiday_flag,
	w.precpt,
	w.avg_temperature,
	w.avg_humidity,
	w.avg_wind_level,
	
	LAG(f.sale_amount, 1) over (partition by f.product_id, f.store_id order by f.Date_dt) as Lag_1_sale,
	LAG(f.sale_amount, 7) over (partition by f.product_id, f.store_id order by f.Date_dt) as Lag_7_sale,
	LAG(f.sale_amount, 14) over (partition by f.product_id, f.store_id order by f.Date_dt) as Lag_14_sale,

	AVG(f.sale_amount) OVER (
		PARTITION BY f.store_id,f.product_id
		ORDER BY f.Date_dt 
		Rows BETWEEN 7 PRECEDING AND 1 PRECEDING	
	) AS Rollmean_7d_sale,

	AVG(f.sale_amount) OVER (
		PARTITION BY f.store_id,f.product_id
		ORDER BY f.Date_dt 
		Rows BETWEEN 14 PRECEDING AND 1 PRECEDING	
	) AS Rollmean_14d_sale,

	STDDEV_SAMP(f.sale_amount) OVER (
            PARTITION BY f.store_id, f.product_id
            ORDER BY f.Date_dt
            ROWS BETWEEN 7 PRECEDING AND 1 PRECEDING
        ) AS Roll_std_7d_sale,

	LAG(f.stockout_hour_cnt, 1) over(
			PARTITION BY f.store_id,f.product_id 
			ORDER BY f.Date_dt
	) AS lag_1_stockout_hrs,

	AVG(f.stockout_hour_cnt) over (
			PARTITION BY f.store_id, f.product_id
			order by f.Date_dt
			ROWS BETWEEN 7 PRECEDING AND 1 PRECEDING
	) AS Rollmean_7d_stockout_hrs,

	SUM(CASE WHEN f.stockout_hour_cnt >0 THEN 1 ELSE 0 END) OVER(
			PARTITION BY f.store_id, f.product_id
			ORDER BY f.Date_dt
			ROWS BETWEEN 7 PRECEDING AND 1 PRECEDING
	)::SMALLINT AS Roll_oos_days_7d
FROM core.fact_sales f
join core.dim_stores s
	using (store_id)
JOIN core.dim_products p
	using (product_id)
JOIN core.dim_calendar c
	using (Date_dt)
JOIN core.dim_store_weather w
	on f.Date_dt = w.Date_dt
	AND f.store_id = w.store_id
)
SELECT * FROM base_series;

CREATE INDEX idx_ml_features_date on data_warehouse.ml_demand_features (Date_dt);
ANALYZE data_warehouse.ml_demand_features;

SELECT
    COUNT(*) AS total_rows,
    MIN(Date_dt) AS start_date,
    MAX(Date_dt) AS end_date,
    COUNT(lag_1_sale) AS non_null_lag1,
    COUNT(lag_7_sale) AS non_null_lag7,
    ROUND(AVG(Rollmean_7d_sale)::NUMERIC, 3) AS avg_roll_7d_sale
FROM data_warehouse.ml_demand_features;