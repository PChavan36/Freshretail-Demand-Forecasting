#%%
# Setup, Configurations, and Imports
import os 
import time
from urllib.parse import quote_plus
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import lightgbm as lgb
from catboost import CatBoostRegressor
from dotenv import load_dotenv
from sqlalchemy import create_engine,text
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error

# %%
# Configuration and Database Connection
SAMPLE_MOD = None
WARMUP_CUTOFF = "2024-04-11"
VAL_START = "2024-06-05"
TEST_START = "2024-06-19"

# Configure model assumptions for Dump and Deactivation
DUMP_COST_PER_UNIT = 1.0            # Over-Forecasting = Dump loss
DEACTIVATION_COST_PER_UNIT = 1.5    # Under-Forecasting = Deactivation loss

Path("Models").mkdir(exist_ok=True)
Path("Reports").mkdir(exist_ok=True)
Path("data/processed").mkdir(parents=True,exist_ok=True)

CACHE_PATH= Path("data/processed/ml_demand_features.parquet")

# %%
# One-time fast extraction: PostgreSQL -> Parquet via DuckDB (C++ engine)
t0 = time.time()
if not CACHE_PATH.exists():
    print("Extracting ml features from postgreSQL via Duckdb (one-time)...")
    load_dotenv()
    pg_uri = (
        f"postgresql://{os.getenv('DB_USER')}:{quote_plus(os.getenv('DB_PASSWORD'))}"
        f"@{os.getenv('DB_HOST')}:{os.getenv('DB_PORT')}/{os.getenv('DB_NAME')}"
    )

    sample_clause = (
        f"AND (ABS(store_id*31 + product_id) % {SAMPLE_MOD})=0"
        if SAMPLE_MOD is not None
        else ""
    )

    con = duckdb.connect()
    con.execute("INSTALL postgres; LOAD postgres;")
    con.execute(f"ATTACH' {pg_uri}' AS pg (TYPE POSTGRES, READ_ONLY);")
    con.execute(f"""
        COPY (
        SELECT *
        FROM pg.data_warehouse.ml_demand_features
        where date_dt >= DATE '{WARMUP_CUTOFF}'
        {sample_clause}
        ) TO '{CACHE_PATH.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);
    """)
    con.close()
    print(f"Saved Parquet snapshot to {CACHE_PATH} in {time.time()- t0:.1f}s")

#%%
# Fast Local load from parquet 
t_load = time.time()
df = pd.read_parquet(CACHE_PATH)

# %%
# Cleaning Date column and stockout column in ml_demand_features data
if "Date_dt" in df.columns:
    df = df.drop(columns = ["Date_dt"])
df["date_dt"] = pd.to_datetime(df["date_dt"])

if "rollmean_7d_stockout_hrs" in df.columns:
    df["rollmean_7d_stockout_hrs"] = pd.to_numeric(df["rollmean_7d_stockout_hrs"], errors='coerce')

#%%
# To make numeric columns compact(float32/int32) so 5 models fit smoothly inside WSL
for col in df.select_dtypes(include=["float64"]).columns:
    df[col] = df[col].astype("float32")

for col in df.select_dtypes(include=["int64"]).columns:
    df[col] = df[col].astype("int32")

mem_mb = df.memory_usage(deep=True).sum()/(1024**2)

print(f"Loaded {len(df):,} rows x {df.shape[1]} cols in {time.time() - t_load:.1f}s | RAM: {mem_mb:.1f} MB")
print(f"Date range: {df['date_dt'].min().date()} to {df['date_dt'].max().date()}")

#%%