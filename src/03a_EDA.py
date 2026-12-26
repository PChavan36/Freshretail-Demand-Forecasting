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
#6. Variance Inflation Factor (VIF)
from statsmodels.stats.outliers_influence import variance_inflation_factor

vif_features= [c for c in num_cols if c!="sale_amount"]
x_vif = df[vif_features].dropna()
if len(x_vif)>0:
    vif_df = pd.DataFrame(
        {
            "feature": vif_features,
            "VIF":[variance_inflation_factor(x_vif.values,i) for i in range(len(vif_features))],
    
        }).sort_values("VIF",ascending=False)
    print("\nVIF (Multicollinearity check):\n",vif_df.round(2) )

# %%
#7. ADF,ACF,PACF for Total Sale and Daily aggregated time series
from statsmodels.tsa.stattools import adfuller

daily_sales = df.groupby("Date_dt")["sale_amount"].sum().sort_index().dropna()
adf_stat, p_val, *_ = adfuller(daily_sales)
print(f"ADF: {adf_stat:.2f}, p_value: {p_val:.4f}({'Stationary' if p_val <0.05 else 'Non-Stationary'})")

# %%
#8. ACF and PACF plots
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
fig, axes = plt.subplots(1,2, figsize=(12,4))
plot_acf(daily_sales, ax=axes[0], lags=30)
plot_pacf(daily_sales, ax=axes[1], lags=30, method='ywm')
axes[0].set_title("ACF of Daily Sales")
axes[1].set_title("PACF of Daily Sales")
plt.tight_layout()
plt.savefig("ACF_PACF_EDA_Reports.png",dpi =150)
plt.show()

#%% END
