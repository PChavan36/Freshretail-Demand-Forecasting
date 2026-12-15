
-- Creating Silver Layer (core) Normalised Star Schema

Drop Table if Exists
		core.fact_sales_stockouts,
		core.dim_store_weather,
		core.dim_calendar,
		core.dim_products,
		core.dim_stores
CASCADE;

-- 1. Dimension: Core.dim_stores

Create Table core.dim_stores(
	store_id INTEGER PRIMARY KEY,
	city_id INTEGER NOT NULL
);

INSERT INTO core.dim_stores(store_id,city_id)
SELECT DISTINCT
	store_id,
	city_id
from data_lake.freshretail_raw
order by store_id;

-- 2. Dimension: core.dim_products

Create Table core.dim_products(
	product_id INTEGER PRIMARY KEY,
	management_group_id INTEGER NOT NULL,
	first_category_id INTEGER NOT NULL,
	second_category_id INTEGER NOT NULL,
	third_category_id INTEGER NOT NULL
);

INSERT INTO core.dim_products(
	product_id,
    management_group_id,
    first_category_id,
    second_category_id,
    third_category_id
)
SELECT DISTINCT
product_id,
    management_group_id,
    first_category_id,
    second_category_id,
    third_category_id
from data_lake.freshretail_raw
order by product_id;

-- 3. Dimension: core.dim_calendar

Create Table core.dim_calendar(
	Date_dt DATE PRIMARY KEY,
	Week_day SMALLINT NOT NULL,
	day_name VARCHAR(10) NOT NULL,
	is_weekend SMALLINT NOT NULL,
	Month_num SMALLINT NOT NULL,
	Week_num SMALLINT NOT NULL,
	Holiday_flag SMALLINT NOT NULL
);
	
INSERT INTO core.dim_calendar(
	Date_dt,
	Week_day,
	day_name,
	is_weekend,
	Month_num,
	Week_num,
	Holiday_flag
)
SELECT DISTINCT 
dt,
EXTRACT(ISODOW FROM dt)::SMALLINT AS Week_day,
TRIM(TO_CHAR(DT,'Day')) as day_name,
CASE WHEN EXTRACT(ISODOW from dt) in (6,7) then 1 else 0 END::smallint as is_weekend,
EXTRACT(MONTH FROM dt)::SMALLINT AS month_num,
EXTRACT(WEEK FROM dt)::SMALLINT AS Week_num,
holiday_flag
FROM data_lake.freshretail_raw
ORDER BY dt;

-- 4. Dimension: core.dim_store_weather 

CREATE TABLE core.dim_store_weather(
Date_dt DATE NOT NULL,
store_id INTEGER NOT NULL,
precpt DOUBLE PRECISION,
avg_temperature DOUBLE PRECISION,
avg_humidity DOUBLE PRECISION,
avg_wind_level DOUBLE PRECISION,
PRIMARY KEY (Date_dt, store_id),
CONSTRAINT fk_weather_calendar FOREIGN KEY (Date_dt) REFERENCES core.dim_calendar(Date_dt),
CONSTRAINT fk_weather_store FOREIGN KEY (store_id) REFERENCES core.dim_stores (store_id)
);

INSERT INTO core.dim_store_weather(
Date_dt,
    store_id,
    precpt,
    avg_temperature,
    avg_humidity,
    avg_wind_level
)
SELECT DISTINCT
    dt,
    store_id,
    precpt,
    avg_temperature,
    avg_humidity,
    avg_wind_level
FROM data_lake.freshretail_raw;

-- 5. Fact Table: core.fact_sales

Create Table core.fact_sales(
Date_dt DATE NOT NULL,
store_id INTEGER NOT NULL,
product_id INTEGER NOT NULL,
sale_amount DOUBLE PRECISION,
hours_sale DOUBLE PRECISION[],
stockout_hour_cnt INTEGER,
hours_stock_status INTEGER[],
discount DOUBLE PRECISION,
activity_flag SMALLINT,
dataset_split VARCHAR(10) NOT NULL
);

INSERT INTO core.fact_sales(
    Date_dt,
    store_id,
    product_id,
    sale_amount,
    hours_sale,
    stockout_hour_cnt,
    hours_stock_status,
    discount,
    activity_flag,
    dataset_split
)
SELECT
    dt,
    store_id,
    product_id,
    sale_amount,
    hours_sale,
    stock_hour6_22_cnt,
    hours_stock_status,
    discount,
    activity_flag,
    dataset_split
FROM data_lake.freshretail_raw;

-- Adding primary key & Foreign Key after Bulk Insert
ALTER TABLE core.fact_sales
	ADD CONSTRAINT pk_fact_sales PRIMARY KEY (Date_dt, store_id, product_id),
	ADD CONSTRAINT fk_fact_calendar FOREIGN KEY (Date_dt) REFERENCES core.dim_calendar(Date_dt),
	ADD CONSTRAINT fk_fact_store FOREIGN KEY (store_id) REFERENCES core.dim_stores (store_id),
    ADD CONSTRAINT fk_fact_product FOREIGN KEY (product_id) REFERENCES core.dim_products (product_id),
    ADD CONSTRAINT fk_fact_weather FOREIGN KEY (dt, store_id) REFERENCES core.dim_store_weather (dt, store_id);

CREATE INDEX idx_fact_series_dt ON core.fact_sales(store_id,product_id, Date_dt);
CREATE INDEX idx_fact_product_id ON core.fact_sales(product_id);
CREATE INDEX idx_fact_split ON core.fact_sales(dataset_split);

-- Refreshing SQL query planner statistics
ANALYZE core.dim_stores;
ANALYZE core.dim_products;
ANALYZE core.dim_calendar;
ANALYZE core.dim_store_weather;
ANALYZE core.fact_sales;

-- Confirming the row count of Silver Layer table: Core
SELECT 'dim_stores'           AS table_name, COUNT(*) AS row_count FROM core.dim_stores
UNION ALL
SELECT 'dim_products',                       COUNT(*) FROM core.dim_products
UNION ALL
SELECT 'dim_calendar',                       COUNT(*) FROM core.dim_calendar
UNION ALL
SELECT 'dim_store_weather',                  COUNT(*) FROM core.dim_store_weather
UNION ALL
SELECT 'fact_sales',               COUNT(*) FROM core.fact_sales;