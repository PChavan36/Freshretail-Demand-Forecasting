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
from sklearn.metrics import mean_squared_error, mean_absolute_error, root_mean_squared_error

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

# 5 High Influencing Time- series features (Zero leakage)
print("\nEngineering 5 new demand-signal features...")
t0 = time.time()

#1. Averages L2WSD for clean same weekday baseline
df["LWSD_2w_mean"]= (
    (df["lag_7_sale"]+df["lag_14_sale"])/2.0
).astype("float32")

#2. short term SKU momentum (>1.0= heating up, <1.0 = cooling down)
df["momentum_ratio"] = (
    df["lag_1_sale"] / (df["rollmean_7d_sale"] + 0.1)
).astype("float32")

#3. 7 day vs 14 day growth delta
df["trend_delta_7v14"] = (
    df["rollmean_7d_sale"] - df["rollmean_14d_sale"]
).astype("float32")

#4. Store level yesterday footfall
df["store_lag1_footfall"] = (
    df.groupby(["store_id", "date_dt"])["lag_1_sale"]
      .transform("sum")
      .astype("float32")
)

# 5. Product-level yesterday chain demand
df["product_lag1_total"] = (
    df.groupby(["product_id", "date_dt"])["lag_1_sale"]
      .transform("sum")
      .astype("float32")
)

#%%
# Part 2:
# Feature Contract and 3 way split

Target_col = "sale_amount"
EXCLUDE_COLS = {Target_col,"stockout_hour_cnt","date_dt"}

Candidate_CAT_COLS = ["store_id", "city_id", "product_id",
    "management_group_id", "first_category_id", "second_category_id", "third_category_id",
    "isodow", "is_weekend", "monthnum", "day_of_month", "holiday_flag", "activity_flag",]

feature_cols = [c for c in df.columns if c not in EXCLUDE_COLS]
cat_cols = [c for c in Candidate_CAT_COLS if c in feature_cols]
num_cols = [c for c in feature_cols if c not in cat_cols]

print(f"\n Total ML features: {len(feature_cols)}({len(num_cols)} numeric, {len(cat_cols)} categorical)")
print("Numeric features:    ", num_cols)
print("Categorical features:", cat_cols)

#%%
# Chronological 3 way split
train_mask = df["date_dt"] < VAL_START
val_mask = (df["date_dt"] >= VAL_START) & (df["date_dt"] < TEST_START)
test_mask = df["date_dt"] >= TEST_START

train_df = df.loc[train_mask].copy()
val_df = df.loc[val_mask].copy()
test_df = df.loc[test_mask].copy()

# Keep only splitted dataset and delete combine dataset(df)
del df

# Checking of date leak in splits
assert train_df["date_dt"].max() < val_df["date_dt"].min(), "Leakage: Train overlaps Val!"
assert val_df["date_dt"].max() < test_df["date_dt"].min(), "Leakage: Val overlaps Test!"
assert "stockout_hour_cnt" not in feature_cols, "Leakage: same-day stockout_hour_cnt in features!"

y_train = train_df[Target_col].values
y_val = val_df[Target_col].values
y_test = test_df[Target_col].values

print("\n--- Chronological Split Summary ---")
for name, split_df in [("Train", train_df), ("Val  ", val_df), ("Test ", test_df)]:
    print(
        f"{name}: {len(split_df):>9,} rows | "
        f"{split_df['date_dt'].min().date()} -> {split_df['date_dt'].max().date()} | "
        f"avg sale_amount = {split_df[Target_col].mean():.4f}"
    )

#%%
# Part 3: 
# Model Evaluation
def evaluation_model(name, y_true, y_pred):
    y_pred = np.clip(y_pred,0.0, None) #To avoid negative forecast

    mae = mean_absolute_error(y_true,y_pred)
    rmse = root_mean_squared_error(y_true,y_pred)

    wape = (np.abs(y_true-y_pred).sum() / (y_true).sum())*100
    Bias = ((y_pred.sum() - y_true.sum())/y_true.sum()) * 100

    dump_units = np.maximum(y_pred - y_true, 0).sum()
    deact_units = np.maximum(y_true - y_pred,0).sum()
    Total_Cost = (dump_units * DUMP_COST_PER_UNIT) + (deact_units * DEACTIVATION_COST_PER_UNIT)
    Forecast_Accuracy = 100-wape

    return {
        "Model": name,
        "WAPE (%)": round(wape,2),
        "Bias (%)" : round(Bias,2),
        "MAE" : round(mae,2),
        "RMSE" : round(rmse,2),
        "Dump_units" : round(dump_units,1),
        "deact_units" : round(deact_units,1),
        "Total_Cost" : round(Total_Cost,1),
        "Forecast_Accuracy" : round(Forecast_Accuracy,1)
    }

# Store results of all models
results = []
test_preds = {}

#%%
# Model 1 : Seasonal Naive (Predict using last week's same-day sales: lag_7_sale)
naive_pred = test_df["lag_7_sale"].fillna(0)
results.append(evaluation_model("Seasonal_naive",y_test, naive_pred))
test_preds["Seasonal_Naive"] = np.clip(naive_pred,0,None)

print(pd.DataFrame(results))

#%%
# Model 2 : Ridge Regression: (Regularized Linear Baseline)
print(f"\nTraining Model 2 : Ridge Regression")
t0 = time.time()

# Preprocessing : 
preprocessor = ColumnTransformer(
    transformers = [
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")) , 
                          ("Scaler",StandardScaler())]) , num_cols),
        ("cat",OneHotEncoder(handle_unknown='ignore'),cat_cols),
    ]
)

ridge_model = Pipeline([
    ("prep", preprocessor),
    ("model",Ridge(alpha=10.0,solver = 'lsqr',random_state=42))
]
)

# Model Training and Testing
ridge_model.fit(train_df[feature_cols], y_train)
ridge_pred = ridge_model.predict(test_df[feature_cols])

print(f"Ridge finished in {time.time()-t0:.1f}s")
results.append(evaluation_model("Ridge_L2",y_test,ridge_pred))
test_preds["Ridge_L2"]= np.clip(ridge_pred, 0, None)

print(pd.DataFrame(results))

#%%
# Model 3 : Lightgbm RMSE

for col in cat_cols:
    train_df[col] = train_df[col].astype("category")
    test_df[col] = test_df[col].astype("category")
    val_df[col] = val_df[col].astype("category")

print(f"\nTraining Model 3 : Lightgbm(RMSE)...")
t0= time.time()

lgbm_rmse = lgb.LGBMRegressor(
    objective="regression",     # Standard RMSE loss
    n_estimators=1500,          # Max trees
    learning_rate=0.05,         # Residual correction rate
    num_leaves=64,              # Max  no. of end leaves per tree 
    subsample = 0.8,            # Use 80% of rows per tree (reduce over-fitting)
    colsample_bytree= 0.8,      # Use 80% of features per tree  
    random_state=42,            # Fix randomness for reproducible result
    n_jobs=-1,                   # use all CPU cores
    verbose = -1,                # Keep terminal output clean (less unwanted logs)
)

lgbm_rmse.fit(
    train_df[feature_cols],y_train,
    eval_set = [(val_df[feature_cols],y_val)],
    callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
)

lgbm_rmse_pred = lgbm_rmse.predict(test_df[feature_cols])
print(f"Lgbm_rmse finished in time:{time.time()-t0}s, (best_iteration:{lgbm_rmse.best_iteration_})")

results.append(evaluation_model("lgbm_rmse",y_test,lgbm_rmse_pred))
test_preds["LGBM_RMSE"] = np.clip(lgbm_rmse_pred,0,None)

#%%
# Model 4 : Lightgbm Tweedie(For Zero - inflated sales dataset)

for col in cat_cols:
    train_df[col] = train_df[col].astype("category")
    test_df[col] = test_df[col].astype("category")
    val_df[col] = val_df[col].astype("category")

print(f"\nTraining Model 4 : Lightgbm(Tweedie)...")
t0= time.time()

lgbm_tweedie = lgb.LGBMRegressor(
    objective="tweedie",
    tweedie_variance_power = 1.3, # 1.0 - Poisson, 2.0 - Gamma, 1.1~1.5 - Retail sales    
    n_estimators=1500,          # Max trees
    learning_rate=0.05,         # Residual correction rate
    num_leaves=64,              # Max  no. of end leaves per tree 
    subsample = 0.8,            # Use 80% of rows per tree (reduce over-fitting)
    colsample_bytree= 0.8,      # Use 80% of features per tree  
    random_state=42,            # Fix randomness for reproducible result
    n_jobs=-1,                   # use all CPU cores
    verbose = -1,                # Keep terminal output clean (less unwanted logs)
)

lgbm_tweedie.fit(
    train_df[feature_cols],y_train,
    eval_set = [(val_df[feature_cols],y_val)],
    callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
)

lgbm_tweedie_pred = lgbm_tweedie.predict(test_df[feature_cols])
print(f"Lgbm_tweedie finished in time:{time.time()-t0}s, (best_iteration:{lgbm_tweedie.best_iteration_})")

results.append(evaluation_model("lgbm_tweedie",y_test,lgbm_tweedie_pred))
test_preds["LGBM_tweedie"] = np.clip(lgbm_tweedie_pred,0,None)

print(pd.DataFrame(results))
#%%
# Model 5 : Catboost Regressor
print(f"\n Training Model 5 : Catboost (RMSE)")
t0 = time.time()

for col in cat_cols:
    train_df[col] = train_df[col].astype(int)
    val_df[col] = val_df[col].astype(int)
    test_df[col] = test_df[col].astype(int)

cat_model = CatBoostRegressor(
    loss_function="RMSE",           # Standard RMSE objective (same as LGBM_RMSE)
    iterations=1000,                # Max tress
    learning_rate=0.08,             # slight faster step size for cpu speed
    depth=6,                        # Symmetric tree depth(6 level = 64 leaves)
    random_seed=42,
    thread_count=-1,                  # Use all the cpu cores
    verbose=100,               # Print progress everyt 100 trees running
    max_ctr_complexity=1
)


cat_model.fit(
    train_df[feature_cols], y_train,
    cat_features=cat_cols,
    eval_set=(val_df[feature_cols],y_val),early_stopping_rounds=50,
)

cat_pred = cat_model.predict(test_df[feature_cols])
print(f"CatBoost finished in {time.time() - t0:.1f}s (best iteration: {cat_model.get_best_iteration()})")

results.append(evaluation_model("cat_model", y_test, cat_pred))
test_preds["Catboost_RMSE"]= np.clip(cat_pred,0, None)

print(f"\n=== Final Model ===")
leaderboard = pd.DataFrame(results).sort_values("Total_Cost")
print(leaderboard.to_string(index=False))

# %%
# Model 6 : Quantile LGBM

# Switching the cat_cols back to "Category" from "int" format
for col in cat_cols:
    train_df[col] = train_df[col].astype("category")
    val_df[col] = val_df[col].astype("category")
    test_df[col] = test_df[col].astype("category")

print(f"\n Training Model 6 : Lightgbm Quantile")
t0= time.time()

lgbm_q60 = lgb.LGBMRegressor(
    objective = "quantile",                      # optimal quantile = 1.5/(1.5 + 1.0) = 0.60
    alpha = 0.6,
    n_estimators= 1500,
    learning_rate= 0.05,
    num_leaves = 63,
    min_child_samples = 80,
    subsample = 0.8,
    subsample_freq= 1,
    colsample_bytree= 0.8,
    random_state= 42,
    n_jobs=-1,
    verbose =-1,
)

lgbm_q60.fit(train_df[feature_cols], y_train,
             eval_set = [(val_df[feature_cols],y_val)],
             callbacks = [lgb.early_stopping(stopping_rounds=50,verbose=False)]
)

lgbm_q60_pred = lgbm_q60.predict(test_df[feature_cols])
print(f"LGBM_quantile_60 finished in {time.time()-t0}s (best_iteration : {lgbm_q60.best_iteration_})")

results.append(evaluation_model("lgbm_q60",y_test,lgbm_q60_pred))
test_preds["lgbm_quantile_60"] = np.clip(lgbm_q60_pred,0,None)

#%%
# Model 7 : 3-Model Ensemble Blend (LGBM RMSE + LGBM Tweedie + Catboost)

p_lgbm_rmse    = test_preds.get("lgbm_rmse", test_preds.get("LGBM_RMSE"))
p_lgbm_tweedie = test_preds.get("lgbm_tweedie", test_preds.get("LGBM_tweedie"))
p_lgbm_q60     = test_preds.get("lgbm_quantile_60", test_preds.get("lgbm_q60", np.clip(lgbm_q60_pred, 0, None)))

Blend_pred = (
    0.25*p_lgbm_rmse + 
    0.20*p_lgbm_tweedie + 
    0.55*p_lgbm_q60
)

results.append(evaluation_model("Ensemble_3Model",y_test, Blend_pred))
test_preds["Ensemble_3Model"] = np.clip(Blend_pred,0,None)

print("\n=== UPDATED 7-MODEL LEADERBOARD ===")
leaderboard = pd.DataFrame(results).sort_values("Total_Cost")
print(leaderboard.to_string(index=False))

#%%
# Model 8 : LGBM MAE 
from scipy.optimize import minimize

#Train LGBM_MAE
print(f"\n Training Model 8 : LightGBM MAE(L1 / Direct WAPE Optimizer)...")
t0= time.time()

lgbm_mae = lgb.LGBMRegressor(
   objective="regression_l1",
    n_estimators=1500,
    learning_rate=0.05,
    num_leaves=63,
    min_child_samples=80,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1,
    verbose=-1, 
)

lgbm_mae.fit(
    train_df[feature_cols], y_train,
    eval_set=[(val_df[feature_cols], y_val)],
    callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
)

lgbm_mae_pred = lgbm_mae.predict(test_df[feature_cols])
print(f"LGBM_MAE finished in {time.time() - t0:.1f}s (best iteration: {lgbm_mae.best_iteration_})")

results.append(evaluation_model("lgbm_mae", y_test, lgbm_mae_pred))
test_preds["lgbm_mae"] = np.clip(lgbm_mae_pred, 0, None)

# To find optimal Blend weights on validation set (Avoid Test Leakage!)
val_matrix = np.column_stack([
    np.clip(lgbm_q60.predict(val_df[feature_cols]),0,None),
    np.clip(lgbm_mae.predict(val_df[feature_cols]),0,None),
    np.clip(lgbm_rmse.predict(val_df[feature_cols]),0,None),
    np.clip(lgbm_tweedie.predict(val_df[feature_cols]),0,None)
])

test_matrix = np.column_stack([
    np.clip(lgbm_q60_pred, 0, None),
    np.clip(lgbm_mae_pred, 0, None),
    np.clip(lgbm_rmse_pred, 0, None),
    np.clip(lgbm_tweedie_pred, 0, None),
])

def val_wape_loss(weights):
    w= weights/np.sum(weights)
    pred = val_matrix @ w
    return np.sum(np.abs(y_val - pred))/ np.sum(y_val)

opt = minimize(
    val_wape_loss,
    x0 = [0.40,0.30,0.20,0.10],
    bounds= [(0,1)]*4,
    method="SLSQP"
)

best_w = opt.x / np.sum(opt.x)
print(
    f"\nVal-Optimized Weights -> Q60: {best_w[0]:.2f} | MAE: {best_w[1]:.2f} "
    f"| RMSE: {best_w[2]:.2f} | Tweedie: {best_w[3]:.2f}"
)

opt_blend_pred = test_matrix @ best_w
results.append(evaluation_model("Ensemble_ValOpt_4M", y_test, opt_blend_pred))
test_preds["Ensemble_ValOpt_4M"] = np.clip(opt_blend_pred, 0, None)

print("\n=== UPDATED 9-MODEL LEADERBOARD ===")
leaderboard = pd.DataFrame(results).sort_values("Total_Cost")
print(leaderboard.to_string(index=False))

# 1. Ensure categorical dtypes are active for LightGBM
for col in cat_cols:
    train_df[col] = train_df[col].astype("category")
    val_df[col]   = val_df[col].astype("category")
    test_df[col]  = test_df[col].astype("category")

# 2. Stockout-censoring weights on TRAIN ONLY (never touch val_df or test_df)
train_oos = train_df["stockout_hour_cnt"].fillna(0).values
w_train = np.where(train_oos >= 12, 0.3, np.where(train_oos >= 6, 0.6, 1.0))

# --- Model 10: Tuned LGBM Q60 (Censoring Weights + L1/L2 Regularization) ---
print("\n[10] Training Tuned LGBM Q60 (Censoring Weights + L1/L2 Reg)...")
t0 = time.time()

lgbm_q60_tuned = lgb.LGBMRegressor(
    objective="quantile",
    alpha=0.60,
    n_estimators=2500,
    learning_rate=0.03,
    num_leaves=95,
    min_child_samples=100,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_alpha=1.0,
    reg_lambda=5.0,
    random_state=42,
    n_jobs=-1,
    verbose=-1,
)

lgbm_q60_tuned.fit(
    train_df[feature_cols], y_train,
    sample_weight=w_train,
    eval_set=[(val_df[feature_cols], y_val)],
    callbacks=[lgb.early_stopping(stopping_rounds=75, verbose=False)],
)

best_iter = lgbm_q60_tuned.best_iteration_ or 500
tuned_pred = lgbm_q60_tuned.predict(test_df[feature_cols])
print(f"Tuned Q60 finished in {time.time() - t0:.1f}s (best iteration: {best_iter})")

results.append(evaluation_model("lgbm_q60_tuned_cw", y_test, tuned_pred))
test_preds["lgbm_q60_tuned_cw"] = np.clip(tuned_pred, 0, None)

# --- Model 11: Refit Tuned LGBM Q60 on Train + Val (Apr 11 -> Jun 18) ---
print("\n[11] Refitting Tuned LGBM Q60 on Train + Val (Apr 11 -> Jun 18)...")
t0 = time.time()

train_val_df = pd.concat([train_df, val_df], ignore_index=True)
for col in cat_cols:
    train_val_df[col] = train_val_df[col].astype("category")
    test_df[col] = pd.Categorical(
        test_df[col], categories=train_val_df[col].cat.categories
    )

y_train_val = train_val_df[Target_col].values
tv_oos = train_val_df["stockout_hour_cnt"].fillna(0).values
w_train_val = np.where(tv_oos >= 12, 0.3, np.where(tv_oos >= 6, 0.6, 1.0))

lgbm_q60_refit = lgb.LGBMRegressor(
    objective="quantile",
    alpha=0.60,
    n_estimators=best_iter,       # Locked from validation early stopping
    learning_rate=0.03,
    num_leaves=95,
    min_child_samples=100,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_alpha=1.0,
    reg_lambda=5.0,
    random_state=42,
    n_jobs=-1,
    verbose=-1,
)

lgbm_q60_refit.fit(
    train_val_df[feature_cols], y_train_val,
    sample_weight=w_train_val,
)

# Free the temporary 3.45M-row DataFrame to keep WSL RAM clean
del train_val_df, y_train_val, tv_oos, w_train_val

refit_pred = lgbm_q60_refit.predict(test_df[feature_cols])
print(f"Refit Q60 finished in {time.time() - t0:.1f}s")

results.append(evaluation_model("lgbm_q60_refit_tv", y_test, refit_pred))
test_preds["lgbm_q60_refit_tv"] = np.clip(refit_pred, 0, None)

# --- Updated 11-Model Leaderboard ---
print("\n=== UPDATED 11-MODEL LEADERBOARD ===")
leaderboard = pd.DataFrame(results).sort_values("Total_Cost")
print(leaderboard.to_string(index=False))