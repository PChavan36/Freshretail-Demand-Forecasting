import os
from urllib.parse import quote_plus
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
import pyarrow.parquet as pq
import pandas as pd

# 1. PostgreSQL Database Connection Test
load_dotenv()

db_host = os.getenv("DB_HOST")
db_port = os.getenv("DB_PORT")
db_name = os.getenv("DB_NAME")
db_user = os.getenv("DB_USER")
db_password = quote_plus(os.getenv("DB_PASSWORD"))

#2. Build the connection string and enging
connection_url = f"postgresql+psycopg2://{db_user}:{db_password}@{db_host}:{db_port}/{db_name}"
engine = create_engine(connection_url)

# 3. Test the connection and verify the database and schemas
with engine.connect() as conn:
    db_check = conn.execute(text("SELECT current_database();")).scalar()
    schemas = conn.execute(text("""
        SELECT schema_name
        FROM information_schema.schemata
        WHERE schema_name IN ('data_lake', 'core', 'data_warehouse')
        ORDER BY schema_name;
    """)).fetchall()

print(f"Connected successfully to database: {db_check}")
print("Verified schemas:", [row[0] for row in schemas])

# 4. Inspect the parquet file and verify its structure
parquet_files = ['data/raw/train.parquet','data/raw/eval.parquet']

for file_path in parquet_files:
    print(f"\n{'='*60}")
    print(f"FILE: {file_path}")
    print(f"{'='*60}")

    pf = pq.ParquetFile(file_path)
    print(f"Total Rows: {pf.metadata.num_rows:,}")
    print(f"Row Groups: {pf.metadata.num_row_groups}")
    print("\n--- Schema (Columns & Data Types) ---")
    print(pf.schema_arrow)

    # Read ONLY the first 5 rows without loading the whole file into RAM
    first_batch = next(pf.iter_batches(batch_size=5))
    sample_df = first_batch.to_pandas()
    print("\n--- First 5 Rows ---")
    print(sample_df.head())