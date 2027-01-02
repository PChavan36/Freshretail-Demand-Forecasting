import os
import time
import io
from urllib.parse import quote_plus

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.types import Date

# Connection to PostgreSQL database (using .env credentials)
load_dotenv()
engine = create_engine(
    f"postgresql+psycopg2://{os.getenv('DB_USER')}:{quote_plus(os.getenv('DB_PASSWORD'))}"
    f"@{os.getenv('DB_HOST')}:{os.getenv('DB_PORT')}/{os.getenv('DB_NAME')}"
)

# Load saved predictions and create Table structure

t0 = time.time()
pred_df = pd.read_parquet("Reports/test_predictions.parquet")
pred_df["date_dt"]= pd.to_datetime(pred_df["date_dt"]).dt.date

# Create an empty table with exact column names & SQL Date type
pred_df.head(0).to_sql(
    name= "fact_indentation_forecast",
    con=engine,
    schema="data_warehouse",
    if_exists="replace",
    index=False,
    dtype={"date_dt":Date()},
)

# Fast Bulk-Load (postgreSQL copy)
buffer= io.StringIO()
pred_df.to_csv(buffer, index=False, header=False)
buffer.seek(0)

with engine.begin() as conn:
    with conn.connection.cursor() as cur:
            cur.copy_expert(
                "Copy data_warehouse.fact_indentation_forecast from STDIN with (format CSV)",
                buffer,
        )

# ADD indexes for efficient joins and filtering
    conn.execute(text("CREATE INDEX idx_fif_date ON data_warehouse.fact_indentation_forecast (date_dt);"))
    conn.execute(text("CREATE INDEX idx_fif_store ON data_warehouse.fact_indentation_forecast (store_id);"))
    conn.execute(text("CREATE INDEX idx_fif_product ON data_warehouse.fact_indentation_forecast (product_id);"))
    conn.execute(text("ANALYZE data_warehouse.fact_indentation_forecast;"))

print(f"Loaded fact_indentation_forecast({len(pred_df):,}rows) in {time.time() - t0:.1f}s")

# Load 8 Model Leaderboard CSV
bench_df = pd.read_csv("Reports/leaderboard.csv")
bench_df.to_sql(
    name= "model_benchmark",
    con=engine,
    schema="data_warehouse",
    if_exists="replace",
    index=False,
)
print(f"Loaded model_benchmark({len(bench_df)}rows)")

# SQL Verification Check

check_sql = text("""
SELECT
    COUNT(*) AS Total_rows,
    MIN(date_dt) as start_date,
    MAX(date_dt) as end_date,
    ROUND(SUM(baseline_dump_units + 1.5 * baseline_deact_units)::numeric, 1) AS baseline_cost,
    ROUND(SUM(champion_dump_units + 1.5 * champion_deact_units)::numeric, 1) AS champion_cost
    FROM data_warehouse.fact_indentation_forecast;
""")

result = pd.read_sql(check_sql, engine)
print("\n--- PostgreSQL Verification ---")
print(result.to_string(index=False))