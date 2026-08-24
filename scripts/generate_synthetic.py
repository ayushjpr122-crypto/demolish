import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = os.getenv("PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW_DATA = os.getenv("RAW_DATA_PATH", os.path.join(BASE_DIR, "raw_data"))
ais_dir = os.path.join(RAW_DATA, "ais_data")
os.makedirs(ais_dir, exist_ok=True)

# Generate synthetic AIS data
np.random.seed(42)
# Using 6-hour interval to keep file compact and fast while spanning 2020-2025
dates = pd.date_range("2020-01-01", "2025-12-31", freq="6h")
vessels = [9123456, 9234567, 9345678, 9456789, 9567890]
vessel_names = {
    9123456: "MV Ocean Pioneer",
    9234567: "MV Pacific Glory",
    9345678: "MV Cape Fortune",
    9456789: "MV Bharat Ratna",
    9567890: "MV Ganga Prosperity"
}
ports = ["Paradip", "Visakhapatnam", "Gangavaram", "Dhamra", "Haldia"]

data = []
for date in dates:
    for vessel in vessels:
        port = np.random.choice(ports)
        status = np.random.choice(["Underway", "At anchor", "Moored"])
        data.append({
            "timestamp": date.strftime("%Y-%m-%d %H:%M:%S"),
            "imo_number": vessel,
            "vessel_name": vessel_names[vessel],
            "latitude": round(float(np.random.uniform(15.0, 22.0)), 4),
            "longitude": round(float(np.random.uniform(80.0, 89.0)), 4),
            "speed": round(float(np.random.uniform(10.0, 14.0) if status == "Underway" else np.random.uniform(0.0, 0.5)), 1),
            "status": status,
            "port": port,
            "anchorage_time": round(float(np.random.uniform(0, 24)), 1),
            "berthing_time": date.strftime("%Y-%m-%d %H:%M:%S") if status == "Moored" else "",
            "departure_time": (date + timedelta(hours=12)).strftime("%Y-%m-%d %H:%M:%S") if status == "Moored" else "",
            "dwell_time": round(float(np.random.uniform(1, 72)), 1),
            "queue_position": int(np.random.randint(1, 5)) if status == "At anchor" else 0
        })

df = pd.DataFrame(data)
out_csv = os.path.join(ais_dir, "synthetic_ais.csv")
df.to_csv(out_csv, index=False)
print(f"✅ Synthetic AIS data generated with {len(df)} records at {out_csv}")
