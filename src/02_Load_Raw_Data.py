import io
import os
import time
from urllib.parse import quote_plus

import pyarrow.parquet as pq
from dotenv import load_dotenv
from sqlalchemy import create_engine
import pandas as pd

load_dotenv()
db_host = os.getenv("DB_HOST")
db_port = os.getenv("DB_PORT")
db_name = os.getenv("DB_NAME")
db_user = os.getenv("DB_USER")
db_password = quote_plus(os.getenv("DB_PASSWORD"))

connection_url = f"postgresql+psycopg2://{db_user}:{db_password}@{db_host}:{db_port}/{db_name}"
engine = create_engine(connection_url)

def format_pg_array(arrow_col):
    """Convert a PyArrow list column ([1, 2]) into PostgreSQL array text ('{1,2}').
    """
    return[
        "{" + ",".join("Null" if v is None else str(v) for v in arr) +"}"
        if arr is not None
        else "" 
        for arr in arrow_col.to_pylist()
    ]

def load_parquet_to_postgres(cursor, file_path, split_label, batch_size=100_000):
    """Stream a Parquet file into data_lake.freshretail_raw using PostgreSQL COPY."""
    pf = pq.ParquetFile(file_path)
    total_rows = pf.metadata.num_rows
    loaded_rows = 0
    start_time = time.time()

    print(f"\nLoading {file_path} ({total_rows:,} rows) as split= '{split_label}'...")

    for batch in pf.iter_batches(batch_size=batch_size):
        # Convert batch to Pandas DataFrame
        df = batch.to_pandas()

        # Convert nested list columns into PostgreSQL array format '{a,b,c}'
        df["hours_sale"]= format_pg_array(batch["hours_sale"])
        df["hours_stock_status"] = format_pg_array(batch["hours_stock_status"])

        # Add our split tag('train' or 'eval')
        df["dataset_split"] = split_label

        # Write batch to an in memory csv buffer (no temporary files on disk)
        buffer = io.StringIO()
        df.to_csv(buffer, index=False, header=False)
        buffer.seek(0)

        cursor.copy_expert(
            "COPY data_lake.freshretail_raw FROM STDIN WITH (FORMAT CSV)",
            buffer,
        )

        loaded_rows += len(df)
        elapsed = time.time() - start_time
        print(f"  -> {loaded_rows:,} / {total_rows:,} rows loaded ({elapsed:.1f}s)")


def main():
    overall_start = time.time()

    # open a raw psycopg2 connection so we can use fast copy
    raw_conn = engine.raw_connection()
    try:
        cur = raw_conn.cursor()

        #Step A: Execute our SQL DDL script to create (or reset) the Bronze table
        print("Running sql/01_create_bronze_table.sql...")
        with open("sql/01_create_bronze_table.sql", "r", encoding="utf-8") as f:
            cur.execute(f.read())
        raw_conn.commit()
        print("Table data_lake.freshretail_raw created successfully.")

        #Step B: Load both train and eval Parquet files
        load_parquet_to_postgres(cur, "data/raw/train.parquet", split_label="train")
        raw_conn.commit()
        load_parquet_to_postgres(cur, "data/raw/eval.parquet", split_label="eval")
        raw_conn.commit()

        # Step C: Verify the final row counts directly from PostgreSQL
        cur.execute("""
            SELECT dataset_split, COUNT(*)
            FROM data_lake.freshretail_raw
            GROUP BY dataset_split
            ORDER BY dataset_split;
        """)
        counts = cur.fetchall()
        print("\n--- PostgreSQL Verification ---")
        for split, cnt in counts:
            print(f"  {split}: {cnt:,} rows")

        total_time = time.time() - overall_start
        print(f"\nBronze layer ingestion complete in {total_time:.1f} seconds!")

        cur.close()
    finally:
        raw_conn.close()


if __name__ == "__main__":
    main()