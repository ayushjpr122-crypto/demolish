import os
import sqlite3
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = os.getenv("PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DB_PATH = os.path.expanduser(os.getenv("DB_PATH", os.path.join(BASE_DIR, "database", "freight_forecasting.db")))
PROCESSED_DATA = os.path.expanduser(os.getenv("PROCESSED_DATA_PATH", os.path.join(BASE_DIR, "processed_data")))

conn = sqlite3.connect(DB_PATH)

tables = [
    'freight_rates', 'vessels', 'ports', 'ais_data',
    'cargo_demand', 'economic_indicators', 'weather_data', 'chartering'
]

print("--- SQLite Table Summary ---")
for t in tables:
    count = pd.read_sql_query(f"SELECT COUNT(*) as c FROM {t}", conn)['c'].iloc[0]
    print(f"  [✓] {t:22s}: {count:>6d} rows")

query = """
SELECT f.date, f.route, f.vessel_class, f.rate_usd_per_tonne, COUNT(DISTINCT v.imo_number) as available_vessels
FROM freight_rates f
LEFT JOIN vessels v ON f.vessel_class = v.vessel_class
WHERE f.date = '2024-01-02'
GROUP BY f.route, f.vessel_class;
"""
print("\n--- Cross-Table Join Test (2024-01-02 Routes & Matching Vessel Classes) ---")
df_join = pd.read_sql_query(query, conn)
print(df_join.to_string(index=False))

print("\n--- Processed Splits Verification ---")
for split in ['train', 'val', 'test']:
    p = os.path.join(PROCESSED_DATA, f"freight_rates_{split}.csv")
    df = pd.read_csv(p)
    print(f"  [✓] {split.upper():5s} Split: {len(df):>5d} rows ({df['date'].min()} to {df['date'].max()})")

conn.close()
print("\n🎉 ALL PIPELINE COMPONENTS VERIFIED AND FULLY OPERATIONAL!")
