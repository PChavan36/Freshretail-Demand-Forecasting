#1. Libraries and Environment Variables loading
import os
from urllib.parse import quote_plus
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

load_dotenv()
engine = create_engine(f"postgresql+psycopg2://{os.getenv('DB_USER')}:{quote_plus(os.getenv('DB_PASSWORD'))}"
    f"@{os.getenv('DB_HOST')}:{os.getenv('DB_PORT')}/{os.getenv('DB_NAME')}"
    )

#2. Verify Connection and Table columns
with engine.connect() as conn:
    cols = pd.read_sql(
            text("""
                SELECT column_name, data_type
                FROM information_schema.columns
                where table_schema = 'data_warehouse'
                and table_name = 'ml_demand_features'
                Order by ordinal_position
                """),
    conn,
    )
print("Columns in ml_demand_features:", len(cols))
stockout_cols = [c for c in cols['column_name'] if 'stockout' in c or "oos" in c]
print("Stockout/oos columns:", stockout_cols)

health = pd.read_sql(
    text("""
        select 
             count(*) as Total_rows,
             MIN(Date_dt)as min_date,
             Max(Date_dt) as max_date,
             AVG(CASE WHEN stockout_hour_cnt>0 THEN 1 ELSE 0 END) as stockout_ratio
        FROM data_warehouse.ml_demand_features
        """ ),
        engine,
)
print("\nHealth Check of ml_demand_features:\n", health)

# 3. Load sample Data for EDA
query = text("""
    select *
    from data_warehouse.ml_demand_features
    where (ABS(store_id * 31 + product_id) % 20)=0
""")
df = pd.read_sql(query,engine)
df["Date_dt"]= pd.to_datetime(df["date_dt"])
print("\nSample Data for EDA:\n", df.head(5))

# 4. Missingness and Summary
null_pct = (df.isnull().mean()*100).round(2).sort_values(ascending=False)
print("\nTop missingness (%):\n",null_pct.head(10))

# %%
print(df.dtypes)

num_cols = [
    "sale_amount", "discount", "precpt", "avg_temperature", "avg_humidity",
    "lag_1_sale", "lag_7_sale", "lag_14_sale",
    "rollmean_7d_sale", "rollmean_14d_sale", "roll_std_7d_sale",
    "lag_1_stockout_hrs", "roll_oos_days_7d",
]

num_cols = [c for c in num_cols if c in df.columns]

# %%
#5 Correlation heatmap (spearman captures )
plt.figure(figsize=(12,8))
corr = df[num_cols].corr(method = 'spearman')
sns.heatmap(corr, annot=True, fmt=".2f", cmap = "coolwarm", center=0)
plt.title("spearman Correlation heatmap :Demand,Lags,Weather and stockouts")
plt.tight_layout()
plt.savefig("Reports_EDA_Spearman.png",dpi =150)
plt.show()

#%%