import os
import pandas as pd
import sqlite3
from sqlalchemy import create_engine
from sklearn.model_selection import train_test_split
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = os.getenv("PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DB_PATH = os.path.expanduser(os.getenv("DB_PATH", os.path.join(BASE_DIR, "database", "freight_forecasting.db")))
PROCESSED_DATA = os.path.expanduser(os.getenv("PROCESSED_DATA_PATH", os.path.join(BASE_DIR, "processed_data")))
os.makedirs(PROCESSED_DATA, exist_ok=True)

engine = create_engine(f"sqlite:///{DB_PATH}")

# Load freight rates
freight = pd.read_sql("SELECT * FROM freight_rates", engine)
freight["date"] = pd.to_datetime(freight["date"])

# Sort chronologically
freight = freight.sort_values("date")

# Split by time (chronological: 70% train, 15% validation, 15% test)
train, temp = train_test_split(freight, test_size=0.3, shuffle=False)
val, test = train_test_split(temp, test_size=0.5, shuffle=False)

# Save splits
train_file = os.path.join(PROCESSED_DATA, "freight_rates_train.csv")
val_file = os.path.join(PROCESSED_DATA, "freight_rates_val.csv")
test_file = os.path.join(PROCESSED_DATA, "freight_rates_test.csv")

train.to_csv(train_file, index=False)
val.to_csv(val_file, index=False)
test.to_csv(test_file, index=False)

print(f"📊 Train: {len(train)} | Val: {len(val)} | Test: {len(test)}")
print(f"   Train range: {train['date'].min().strftime('%Y-%m-%d')} to {train['date'].max().strftime('%Y-%m-%d')}")
print(f"   Val range:   {val['date'].min().strftime('%Y-%m-%d')} to {val['date'].max().strftime('%Y-%m-%d')}")
print(f"   Test range:  {test['date'].min().strftime('%Y-%m-%d')} to {test['date'].max().strftime('%Y-%m-%d')}")
