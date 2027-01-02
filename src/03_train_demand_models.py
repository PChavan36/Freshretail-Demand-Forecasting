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
# GridsearchCV for Champion Model Hyperparameter Tuning 
import gc
from sklearn.metrics import make_scorer
from sklearn.model_selection import GridSearchCV, PredefinedSplit

gc.collect()
print("\nRunning GridSearchCV for lgbm_q60...")
t0 = time.time()

# Custom scorer : Lower Total_Cost is better
def total_cost_loss(y_true, y_pred):
    y_pred = np.clip(y_pred, 0, None)
    dump = np.maximum(y_pred-y_true,0).sum()
    deact = np.maximum(y_true-y_pred,0).sum()
    return (dump* DUMP_COST_PER_UNIT) + (deact*DEACTIVATION_COST_PER_UNIT)

cost_scorer = make_scorer(total_cost_loss, greater_is_better=False)

# Deterministic 25% Store-sku slice (keep full series intact, efficient ram usage)
tr_mask = (np.abs(train_df["store_id"].astype(int) * 31 + train_df["product_id"].astype(int)) % 4) == 0
val_mask = (np.abs(val_df["store_id"].astype(int) * 31 + val_df["product_id"].astype(int)) % 4) == 0

tr_sub = train_df.loc[tr_mask]
val_sub = val_df.loc[val_mask]

# Combine Train(-1) and val(0) for PredefinedSplit, as gridsearchcv does not support separate train/val datasets
X_tune = pd.concat([tr_sub[feature_cols], val_sub[feature_cols]], ignore_index=True)
Y_tune = np.concatenate([tr_sub[Target_col].values, val_sub[Target_col].values])


test_fold = np.concatenate([
    np.full(len(tr_sub),-1, dtype=int), np.zeros(len(val_sub), dtype=int),
])
del tr_sub, val_sub, tr_mask, val_mask
gc.collect()

for col in cat_cols:
    X_tune[col] = X_tune[col].astype("category")

ps= PredefinedSplit(test_fold)

# GridSearchCV hyperparameter grid (12 combinations)
param_grid = {
    "alpha": [0.58, 0.60, 0.64],
    "num_leaves": [63,127],
    "min_child_samples": [50, 100],
}

base_lgb = lgb.LGBMRegressor(
    objective = "quantile",
    n_estimators= 300,
    learning_rate = 0.05,
    subsample = 0.80,
    subsample_freq = 1,
    colsample_bytree = 0.80,
    random_state = 42,
    n_jobs = -1,
    verbose = -1,
)

grid_search = GridSearchCV(
    estimator = base_lgb,
    param_grid = param_grid,
    scoring = cost_scorer,
    refit = False,
    cv = ps,
    n_jobs = 1,
    verbose = 2,
)

grid_search.fit(X_tune, Y_tune)
del X_tune, Y_tune, test_fold # Free temporary memory right away
gc.collect()

print(f"GridSearchCV finished in {time.time()-t0:.1f}s")
print("Best hyperparameters:", grid_search.best_params_)

#%%
# Train final tuned lgbm_q60 on Train set with early stopping on val
print("\nTraining Final Tuned lgbm_q60 with Best Hyperparameters...")
t0 = time.time()

for col in cat_cols:
    train_df[col] = train_df[col].astype("category")
    val_df[col]   = val_df[col].astype("category")
    test_df[col]  = test_df[col].astype("category")

lgbm_q60_tuned = lgb.LGBMRegressor(
    objective="quantile",
    n_estimators=1500,
    learning_rate=0.05,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1,
    verbose=-1,
    **grid_search.best_params_,
)

lgbm_q60_tuned.fit(
    train_df[feature_cols], y_train,
    eval_set=[(val_df[feature_cols], y_val)],
    callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
)

lgbm_q60_tuned_pred = lgbm_q60_tuned.predict(test_df[feature_cols])
print(f"Tuned lgbm_q60 finished in {time.time() - t0:.1f}s (best iteration: {lgbm_q60_tuned.best_iteration_})")

results.append(evaluation_model("lgbm_q60_grid", y_test, lgbm_q60_tuned_pred))
test_preds["lgbm_q60_grid"] = np.clip(lgbm_q60_tuned_pred, 0, None)

print("\n=== FINAL 8-MODEL LEADERBOARD ===")
leaderboard = pd.DataFrame(results).sort_values("Total_Cost")
print(leaderboard.to_string(index=False))


#%%
# # ============================================================================
# # QUICK ERROR ANALYSIS ON VAL_DF (Leak-Free: Never Inspect Test to Tune)
# # ============================================================================
# val_err = val_df[["store_id", "product_id", "first_category_id", "rollmean_7d_sale", "stockout_hour_cnt"]].copy()
# val_err["actual"] = y_val
# val_err["pred"] = np.clip(lgbm_q60.predict(val_df[feature_cols]), 0, None)
# val_err["abs_err"] = np.abs(val_err["actual"] - val_err["pred"])
# val_err["bias_err"] = val_err["pred"] - val_err["actual"]

# def slice_wape(df_in, group_col):
#     g = df_in.groupby(group_col, observed=True).agg(
#         rows=("actual", "size"),
#         actual_sum=("actual", "sum"),
#         abs_err_sum=("abs_err", "sum"),
#         bias_sum=("bias_err", "sum"),
#     )
#     g["WAPE_%"] = (g["abs_err_sum"] / g["actual_sum"] * 100).round(2)
#     g["Bias_%"] = (g["bias_sum"] / g["actual_sum"] * 100).round(2)
#     g["Share_of_Total_Err_%"] = (g["abs_err_sum"] / g["abs_err_sum"].sum() * 100).round(2)
#     return g.sort_values("Share_of_Total_Err_%", ascending=False)

# # 1. Error by Sales Volume Tier (Slow vs. Medium vs. Fast Movers)
# val_err["vol_tier"] = pd.cut(
#     val_err["rollmean_7d_sale"].fillna(0),
#     bins=[-1, 0.5, 1.5, 5.0, 9999],
#     labels=["Slow (<=0.5)", "Mid (0.5-1.5)", "Fast (1.5-5)", "Hero (>5)"],
# )
# print("\n--- WAPE by Volume Tier (Val) ---")
# print(slice_wape(val_err, "vol_tier"))

# # 2. Error by Top 10 Categories Driving Total Error
# print("\n--- Top 10 Categories by Error Share (Val) ---")
# print(slice_wape(val_err, "first_category_id").head(10))

# # 3. Error by Top 10 Products Driving Total Error
# print("\n--- Top 10 Products by Error Share (Val) ---")
# print(slice_wape(val_err, "product_id").head(10))
# # %%

# # Test routing Slow movers (<=0.5) to lgbm_tweedie and everything else to lgbm_q60
# slow_mask_test = (test_df["rollmean_7d_sale"].fillna(0) <= 0.5).values
# routed_pred = np.where(slow_mask_test, test_preds["LGBM_tweedie"], test_preds["lgbm_quantile_60"])

# print(pd.DataFrame([
#     evaluation_model("lgbm_q60 (Global)", y_test, test_preds["lgbm_quantile_60"]),
#     evaluation_model("Tier_Routed (Tweedie_Slow + Q60)", y_test, routed_pred),
# ]).to_string(index=False))

# Feature Model Importance for Champion Model (lgbm_q60)
import joblib

# Save the Model 8 Benchmark Leaderboard
leaderboard.to_csv("Reports/leaderboard.csv", index=False)

# Extract, plot & save feature Importance
importance_df = pd.DataFrame({
    "feature": feature_cols,
    "importance": lgbm_q60.booster_.feature_importance(importance_type="gain"),
}).sort_values("importance",ascending=False)

top_15 = importance_df.head(15).iloc[::-1]  # Reverse for horizontal bar chart

plt.figure(figsize=(10,6))
plt.barh(top_15["feature"], top_15["importance"],color = "#2b6cb0")
plt.title("Top 15 Demand Drivers — Champion Model (LightGBM Quantile α=0.60)")
plt.xlabel("Total Gain (Error Reduction)")
plt.tight_layout()
plt.savefig("Reports/feature_importance.png", dpi=300)
plt.show()

print("Saved: reports/feature_importance.png")
print("\nTop 10 Most Important Features:\n", importance_df.head(10).to_string(index=False))

#Saving the champion model and metadata bundle
model_bundle = {
    "model": lgbm_q60,
    "model_name": "lgbm_q60",
    "feature_cols": feature_cols,
    "cat_cols": cat_cols,
    "num_cols": num_cols,
    "cat_categories": {
        c: list(test_df[c].cat.categories)
        for c in cat_cols
        if isinstance(test_df[c].dtype, pd.CategoricalDtype)
    },
    "target_col": Target_col,
    "leaderboard": leaderboard,
    "alpha":0.60,
    "dump_cost_per_unit": DUMP_COST_PER_UNIT,
    "deactivation_cost_per_unit": DEACTIVATION_COST_PER_UNIT,
}
joblib.dump(model_bundle, "best_demand_model.joblib")
print("Saved: models/best_demand_model.joblib")

# Safe prediction lookup helper function for downstream analysis and reporting
def get_pred(keywords, exclude=None):
    for k, v in test_preds.items():
        kl = k.lower()
        if all(w in kl for w in keywords) and (exclude is None or exclude not in kl ):
            return np.asarray(v, dtype=np.float32)
    raise KeyError(f"Missing {keywords} in test_preds key: {list(test_preds.keys())}")

# Select Columns and clean ID types

candidate_export_cols = [
   "date_dt", "store_id", "city_id", "product_id",
    "first_category_id", "discount", "activity_flag",
    "holiday_flag", "is_weekend", "stockout_hour_cnt",
]
export_cols = [c for c in candidate_export_cols if c in test_df.columns]
pred_export = test_df[export_cols].copy()

for c in ["store_id", "city_id", "product_id", "first_category_id"]:
    if c in pred_export.columns:
        pred_export[c] = pred_export[c].astype("int32")

# Attach Actuals, Predictions, and operational Errors
pred_export["actual_sale"] = np.asarray(y_test, dtype=np.float32)
pred_export["baseline_pred"]  = get_pred(["naive"])
pred_export["lgbm_rmse_pred"] = get_pred(["rmse"])
pred_export["champion_pred"]  = get_pred(["lgbm_quantile_60"], exclude="grid")

pred_export["baseline_dump_units"]  = np.maximum(pred_export["baseline_pred"] - pred_export["actual_sale"], 0.0)
pred_export["baseline_deact_units"] = np.maximum(pred_export["actual_sale"] - pred_export["baseline_pred"], 0.0)
pred_export["champion_dump_units"]  = np.maximum(pred_export["champion_pred"] - pred_export["actual_sale"], 0.0)
pred_export["champion_deact_units"] = np.maximum(pred_export["actual_sale"] - pred_export["champion_pred"], 0.0)

pred_export.to_parquet("reports/test_predictions.parquet", index=False)
print(f"Saved: reports/test_predictions.parquet ({len(pred_export):,} rows)")

# Multi level Accuracy Check
print("\n=== CHAMPION FORECAST ACCURACY BY PLANNING LEVEL ===")
def print_level_accuracy(label,group_col):
    agg = (
        pred_export.assign(iso_week=pred_export["date_dt"].dt.isocalendar().week.astype("int32"))
        .groupby(group_col, observed=True)[["actual_sale","champion_pred"]]
        .sum()
    )
    wape = (agg["actual_sale"] - agg["champion_pred"]).abs().sum()/agg["actual_sale"].sum()*100
    print(f"{label:<32} | WAPE= {wape:5.2f}% | Accuarcy: {100 - wape:5.2f}%")

print_level_accuracy("Daily x Store x SKU (Raw)", ["date_dt", "store_id", "product_id"])
print_level_accuracy("Weekly x Store x SKU", ["iso_week", "store_id", "product_id"])
print_level_accuracy("Daily x Store x Category", ["date_dt", "store_id", "first_category_id"])
print_level_accuracy("Weekly x Store x Category", ["iso_week", "store_id", "first_category_id"])
print_level_accuracy("Daily x Store Total", ["date_dt", "store_id"])
print_level_accuracy("Daily Network Total", ["date_dt"])

print("\nPhase 5 Complete!")