import os
import sys
import pickle
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from dotenv import load_dotenv
from sklearn.linear_model import Ridge

load_dotenv()

BASE_DIR = os.getenv("PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROCESSED_DATA = os.getenv("PROCESSED_DATA_PATH", os.path.join(BASE_DIR, "processed_data"))

# Load datasets to fit production predictor
train_df = pd.read_csv(os.path.join(PROCESSED_DATA, "freight_rates_train.csv"))
val_df = pd.read_csv(os.path.join(PROCESSED_DATA, "freight_rates_val.csv"))
test_df = pd.read_csv(os.path.join(PROCESSED_DATA, "freight_rates_test.csv"))
full_df = pd.concat([train_df, val_df, test_df], ignore_index=True)

# Build feature pipeline
def train_production_model(df):
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["month"] = df["date"].dt.month
    df["quarter"] = df["date"].dt.quarter
    df["dayofweek"] = df["date"].dt.dayofweek

    # Route multipliers and vessel class encoding
    df = pd.get_dummies(df, columns=["route", "vessel_class"], drop_first=True)
    drop_cols = ["date", "rate_usd_per_tonne", "rate_usd_per_day", "source"]
    feat_cols = [c for c in df.columns if c not in drop_cols]

    X = df[feat_cols].fillna(0)
    y = df["rate_usd_per_tonne"]

    model = Ridge(alpha=1.0)
    model.fit(X, y)
    return model, feat_cols, df

model, feat_cols, df_encoded = train_production_model(full_df)

def predict_rate(route_name, vessel_class, cargo_tonnes=None, current_bdi=1850.0):
    # Route distance and port speed estimates
    route_details = {
        "Richards Bay to Paradip": {"distance_nm": 4600, "bunker_tons": 650, "days": 16},
        "Gladstone to Visakhapatnam": {"distance_nm": 5200, "bunker_tons": 720, "days": 18},
        "Newcastle to Dhamra": {"distance_nm": 5400, "bunker_tons": 750, "days": 19},
        "South Africa to Gangavaram": {"distance_nm": 4700, "bunker_tons": 480, "days": 16},
        "Tanjung Bara to Haldia": {"distance_nm": 2100, "bunker_tons": 240, "days": 8}
    }

    info = route_details.get(route_name, {"distance_nm": 4500, "bunker_tons": 500, "days": 15})

    # Prepare single row feature vector
    row = {c: 0 for c in feat_cols}
    row["bdi"] = current_bdi
    row["bci"] = current_bdi * 1.5 if vessel_class == "Capesize" else current_bdi
    row["bpi"] = current_bdi * 1.1 if vessel_class == "Panamax" else current_bdi
    row["bsi"] = current_bdi * 0.9 if vessel_class == "Supramax" else current_bdi
    row["bhi"] = current_bdi * 0.7 if vessel_class == "Handysize" else current_bdi
    row["month"] = datetime.now().month
    row["quarter"] = (datetime.now().month - 1) // 3 + 1
    row["dayofweek"] = datetime.now().weekday()

    route_col = f"route_{route_name}"
    vessel_col = f"vessel_class_{vessel_class}"
    if route_col in row:
        row[route_col] = 1
    if vessel_col in row:
        row[vessel_col] = 1

    input_df = pd.DataFrame([row])
    pred_rate = float(model.predict(input_df)[0])
    pred_rate = max(5.0, pred_rate)

    if cargo_tonnes is None:
        cargo_tonnes = 170000 if vessel_class == "Capesize" else (75000 if vessel_class == "Panamax" else 55000)

    total_freight_cost = pred_rate * cargo_tonnes
    daily_tce = (total_freight_cost - (info["bunker_tons"] * 620.0)) / info["days"]

    return {
        "route": route_name,
        "vessel_class": vessel_class,
        "cargo_tonnes": int(cargo_tonnes),
        "rate_usd_per_tonne": round(pred_rate, 2),
        "total_freight_cost_usd": round(total_freight_cost, 2),
        "estimated_transit_days": info["days"],
        "daily_tce_usd_day": round(max(0, daily_tce), 2),
        "bdi_index_used": current_bdi
    }

if __name__ == "__main__":
    print("=" * 105)
    print(" 🚢 LIVE FREIGHT RATE FORECASTING & VOYAGE COST ESTIMATOR")
    print("=" * 105)

    routes = [
        ("Richards Bay to Paradip", "Capesize", 165000),
        ("Gladstone to Visakhapatnam", "Capesize", 175000),
        ("South Africa to Gangavaram", "Panamax", 75000),
        ("Tanjung Bara to Haldia", "Supramax", 55000),
        ("Newcastle to Dhamra", "Capesize", 180000)
    ]

    print(f"{'Route':<28} | {'Class':<10} | {'Cargo (MT)':<12} | {'Rate ($/t)':<11} | {'Total Cost ($)':<16} | {'Transit'}")
    print("-" * 105)

    for r_name, v_class, qty in routes:
        res = predict_rate(r_name, v_class, qty, current_bdi=2050.0)
        print(f"{res['route']:<28} | {res['vessel_class']:<10} | {res['cargo_tonnes']:<12,d} | ${res['rate_usd_per_tonne']:<10.2f} | ${res['total_freight_cost_usd']:<15,.2f} | {res['estimated_transit_days']} days")

    print("=" * 105)
    print("\n💡 Custom Quote Example (Cape to Paradip @ BDI 2200):")
    quote = predict_rate("Richards Bay to Paradip", "Capesize", cargo_tonnes=160000, current_bdi=2200.0)
    for k, v in quote.items():
        if isinstance(v, float):
            print(f"  • {k.replace('_', ' ').title():<25}: ${v:,.2f}" if "usd" in k or "rate" in k or "cost" in k else f"  • {k.replace('_', ' ').title():<25}: {v}")
        elif isinstance(v, int):
            print(f"  • {k.replace('_', ' ').title():<25}: {v:,}")
        else:
            print(f"  • {k.replace('_', ' ').title():<25}: {v}")
