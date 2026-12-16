-- Business EDA on Silver Star Schema(Core)

SELECT 
	Count(*) as Total_Data,
	Round(AVG(sale_amount)::Numeric,3) as avg_daily_sales,
	Round(Sum(sale_amount)::Numeric,2) as Total_sales,
	Round(sum(CASE WHEN stockout_hour_cnt>0 THEN 1 ELSE 0 END)*100.0/COUNT(*)::Numeric,2) as Total_stockout_days_pct,
	Round(AVG(CASE WHEN stockout_hour_cnt>0 THEN stockout_hour_cnt END)::Numeric,2) as AVG_Stockout_hrs
FROM core.fact_sales;

-- 2. Weekday vs Weekend Demand & Stockout Pattern
SELECT 
	EXTRACT(ISODOW from Date_dt)as Week_num,
	To_char(Date_dt,'Dy')as Day_name,
	Round(AVG(sale_amount)::Numeric,3) as avg_daily_sales,
	Round(sum(CASE WHEN stockout_hour_cnt>0 THEN 1 ELSE 0 END)*100.0/COUNT(*)::Numeric,2) as Stockout_rate_pct
from core.fact_sales
GROUP BY EXTRACT(ISODOW FROM Date_dt), TO_CHAR(Date_dt,'Dy')
order by Week_num;

--3. Impact of Stockouts on Observed Sales
SELECT 
	CASE 
		WHEN stockout_hour_cnt = 0 THEN 'No_stockout'
		WHEN stockout_hour_cnt BETWEEN 1 AND 4 THEN '1_Light_OOS (1-4 hrs)'
		WHEN stockout_hour_cnt BETWEEN 5 AND 10 THEN '2_Heavy_OOS (5-10 hrs)'
		ELSE 'Severe_OOS (11+ hrs)'
	END AS Stockout_Bucket,
	COUNT(*) AS Total_Rows,
	ROUND(AVG(sale_amount)::Numeric,3) as avg_observed_sales
From core.fact_sales
Group by 1
Order by 1;

-- 4. Top 10 Categories by Total Sales & Volatility

SELECT
	p.first_category_id as Category,
	COUNT(DISTINCT f.product_id) as sku_count,
	ROUND(SUM(f.sale_amount)::numeric,1) as Total_Sales,
	ROUND(AVG(f.sale_amount)::numeric,2) as Avg_Sales,
	ROUND(STDDEV(f.sale_amount)::numeric,2) as Sales_Volatility_std,
	ROUND(SUM(CASE WHEN f.stockout_hour_cnt > 0 THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) AS stockout_rate_pct
from core.fact_sales f
join core.dim_products p
	on f.product_id = p.product_id
GROUP BY p.first_category_id
order by Total_Sales desc
LIMIT 10;