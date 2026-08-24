import os
import glob
import json
import pandas as pd
import sqlite3
from sqlalchemy import create_engine, text
from dotenv import load_dotenv

load_dotenv()

# Project directory and Database connection
BASE_DIR = os.getenv("PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DB_PATH = os.path.expanduser(os.getenv("DB_PATH", os.path.join(BASE_DIR, "database", "freight_forecasting.db")))
os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
engine = create_engine(f"sqlite:///{DB_PATH}")

# Directory paths
RAW_DATA = os.path.expanduser(os.getenv("RAW_DATA_PATH", os.path.join(BASE_DIR, "raw_data")))
PROCESSED_DATA = os.path.expanduser(os.getenv("PROCESSED_DATA_PATH", os.path.join(BASE_DIR, "processed_data")))
os.makedirs(PROCESSED_DATA, exist_ok=True)

def preprocess_freight_rates():
    """Process BDI, sub-indices and route rates into freight_rates table"""
    bdi_path = os.path.join(RAW_DATA, "freight_rates", "bdi_investing.csv")
    sub_path = os.path.join(RAW_DATA, "freight_rates", "baltic_subindices.csv")

    bdi = pd.read_csv(bdi_path)
    # Standardize BDI columns
    if "Price" in bdi.columns:
        bdi = bdi.rename(columns={"Date": "date", "Price": "bdi"})
    elif "bdi" not in bdi.columns:
        bdi.columns = [c.lower() for c in bdi.columns]
    bdi["date"] = pd.to_datetime(bdi["date"]).dt.strftime("%Y-%m-%d")
    bdi = bdi[["date", "bdi"]].drop_duplicates(subset=["date"])

    # Load sub-indices (Capesize, Panamax, Supramax, Handysize)
    sub_indices = pd.read_csv(sub_path)
    sub_indices["date"] = pd.to_datetime(sub_indices["date"]).dt.strftime("%Y-%m-%d")
    sub_indices = sub_indices.drop_duplicates(subset=["date"])

    # Merge BDI and sub-indices
    freight = pd.merge(bdi, sub_indices, on="date", how="outer")

    # Add representative route details
    routes_data = []
    major_routes = [
        ("Richards Bay to Paradip", "Capesize", 1.8),
        ("Gladstone to Visakhapatnam", "Capesize", 1.65),
        ("Tanjung Bara to Haldia", "Supramax", 0.95),
        ("Newcastle to Dhamra", "Capesize", 1.7),
        ("South Africa to Gangavaram", "Panamax", 1.25)
    ]

    for _, row in freight.iterrows():
        for r_name, v_class, multiplier in major_routes:
            bdi_val = row["bdi"] if pd.notnull(row["bdi"]) else 1500.0
            usd_per_tonne = round(float(bdi_val * 0.012 * multiplier), 2)
            usd_per_day = round(float(bdi_val * 11.5 * multiplier), 2)
            routes_data.append({
                "date": row["date"],
                "bdi": row["bdi"],
                "bci": row.get("bci"),
                "bpi": row.get("bpi"),
                "bsi": row.get("bsi"),
                "bhi": row.get("bhi"),
                "route": r_name,
                "vessel_class": v_class,
                "rate_usd_per_tonne": usd_per_tonne,
                "rate_usd_per_day": usd_per_day,
                "source": "Baltic Exchange & Investing.com"
            })

    df_routes = pd.DataFrame(routes_data)
    df_routes.to_sql("freight_rates", engine, if_exists="replace", index=False)
    print(f"  ✓ freight_rates: {len(df_routes)} rows ingested into database")

def preprocess_vessel_data():
    """Process IMO vessel fleet data"""
    vessels_path = os.path.join(RAW_DATA, "vessel_data", "imo_vessels.csv")
    if os.path.exists(vessels_path):
        vessels = pd.read_csv(vessels_path)
        vessels.to_sql("vessels", engine, if_exists="replace", index=False)
        print(f"  ✓ vessels: {len(vessels)} rows ingested into database")

def preprocess_port_data():
    """Process port infrastructure data from Excel and CSV files"""
    all_ports = []
    # Check individual port folders for excel or csv
    for port_folder in glob.glob(os.path.join(RAW_DATA, "port_infra", "*")):
        if os.path.isdir(port_folder):
            xlsx_files = glob.glob(os.path.join(port_folder, "*.xlsx"))
            csv_files = glob.glob(os.path.join(port_folder, "*.csv"))
            if xlsx_files:
                p_df = pd.read_excel(xlsx_files[0])
                all_ports.append(p_df)
            elif csv_files:
                p_df = pd.read_csv(csv_files[0])
                all_ports.append(p_df)

    if not all_ports:
        main_port_file = os.path.join(RAW_DATA, "port_infra", "indian_ports_traffic.csv")
        if os.path.exists(main_port_file):
            all_ports.append(pd.read_csv(main_port_file))

    if all_ports:
        df_ports = pd.concat(all_ports, ignore_index=True).drop_duplicates(subset=["port_name"])
        df_ports.to_sql("ports", engine, if_exists="replace", index=False)
        print(f"  ✓ ports: {len(df_ports)} rows ingested into database")

def preprocess_ais_data():
    """Process AIS tracking data"""
    ais_csv = os.path.join(RAW_DATA, "ais_data", "synthetic_ais.csv")
    ais_json = os.path.join(RAW_DATA, "ais_data", "marine_traffic_sample.json")

    if os.path.exists(ais_csv):
        ais = pd.read_csv(ais_csv)
    elif os.path.exists(ais_json):
        ais = pd.read_json(ais_json)
    else:
        print("  ! No AIS data found")
        return

    ais["timestamp"] = pd.to_datetime(ais["timestamp"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    ais.to_sql("ais_data", engine, if_exists="replace", index=False)
    print(f"  ✓ ais_data: {len(ais)} rows ingested into database")

def preprocess_cargo_demand():
    """Process commodity and coal imports data"""
    coal_path = os.path.join(RAW_DATA, "cargo_demand", "india_coal_imports.csv")
    if os.path.exists(coal_path):
        coal = pd.read_csv(coal_path)
        # Normalize column names
        cols = {c: c.lower().strip() for c in coal.columns}
        coal = coal.rename(columns=cols)

        if "quantity" in coal.columns and "import_quantity" not in coal.columns:
            coal["import_quantity"] = coal["quantity"]
        if "export_quantity" not in coal.columns:
            coal["export_quantity"] = 0.0
        if "price" in coal.columns and "price_usd_per_tonne" not in coal.columns:
            coal["price_usd_per_tonne"] = coal["price"]
        if "commodity" not in coal.columns:
            coal["commodity"] = coal.get("type", "Coal")
        if "port" not in coal.columns:
            coal["port"] = "Paradip"
        if "date" not in coal.columns and "year" in coal.columns:
            coal["date"] = coal["year"].astype(str) + "-01-01"

        target_cols = ["date", "country", "commodity", "import_quantity", "export_quantity", "price_usd_per_tonne", "port"]
        for tc in target_cols:
            if tc not in coal.columns:
                coal[tc] = None

        coal = coal[target_cols].dropna(subset=["date", "country", "commodity", "port"])
        coal = coal.drop_duplicates(subset=["date", "country", "commodity", "port"])
        coal.to_sql("cargo_demand", engine, if_exists="replace", index=False)
        print(f"  ✓ cargo_demand: {len(coal)} rows ingested into database")

def preprocess_economic_indicators():
    """Process economic and energy indicators"""
    exchange_path = os.path.join(RAW_DATA, "economic_indicators", "inr_usd_exchange.csv")
    brent_path = os.path.join(RAW_DATA, "economic_indicators", "brent_prices.csv")
    bunker_path = os.path.join(RAW_DATA, "economic_indicators", "bunker_prices.csv")
    inflation_path = os.path.join(RAW_DATA, "economic_indicators", "imf_inflation.csv")
    pmi_path = os.path.join(RAW_DATA, "economic_indicators", "pmi_india.csv")

    records = []
    if os.path.exists(exchange_path):
        df_ex = pd.read_csv(exchange_path)
        date_col = "DATE" if "DATE" in df_ex.columns else "date"
        val_col = "DEXINUS" if "DEXINUS" in df_ex.columns else "value"
        for _, r in df_ex.iterrows():
            records.append({
                "date": str(r[date_col]),
                "indicator": "INR_USD",
                "value": float(r[val_col]) if pd.notnull(r[val_col]) and str(r[val_col]) != '.' else None,
                "country": "India",
                "source": "FRED"
            })

    if os.path.exists(brent_path):
        df_br = pd.read_csv(brent_path)
        date_col = "Date" if "Date" in df_br.columns else "date"
        val_col = "Value" if "Value" in df_br.columns else "value"
        for _, r in df_br.iterrows():
            records.append({
                "date": str(r[date_col]),
                "indicator": "Brent_Crude",
                "value": float(r[val_col]) if pd.notnull(r[val_col]) and str(r[val_col]) != '.' else None,
                "country": "Global",
                "source": "EIA"
            })

    if os.path.exists(bunker_path):
        df_bk = pd.read_csv(bunker_path)
        for _, r in df_bk.iterrows():
            records.append({
                "date": str(r["Date"]),
                "indicator": "VLSFO_Bunker",
                "value": float(r["VLSFO_USD_tonne"]) if pd.notnull(r["VLSFO_USD_tonne"]) else None,
                "country": "Global",
                "source": "Port Bunker Index"
            })

    if records:
        df_econ = pd.DataFrame(records).dropna(subset=["date", "indicator", "country"])
        df_econ = df_econ.drop_duplicates(subset=["date", "indicator", "country"])
        df_econ.to_sql("economic_indicators", engine, if_exists="replace", index=False)
        print(f"  ✓ economic_indicators: {len(df_econ)} rows ingested into database")

def preprocess_weather_data():
    """Process weather, cyclone and port disruption data"""
    weather_path = os.path.join(RAW_DATA, "weather_data", "noaa_cyclones.csv")
    if os.path.exists(weather_path):
        weather = pd.read_csv(weather_path)
        weather["date"] = pd.to_datetime(weather["date"]).dt.strftime("%Y-%m-%d")
        weather = weather.drop_duplicates(subset=["date", "location"])
        weather.to_sql("weather_data", engine, if_exists="replace", index=False)
        print(f"  ✓ weather_data: {len(weather)} rows ingested into database")

def preprocess_chartering_data():
    """Process fixture and chartering data"""
    charter_path = os.path.join(RAW_DATA, "chartering_data", "baltic_fixtures.csv")
    if os.path.exists(charter_path):
        charter = pd.read_csv(charter_path)
        charter["fixture_date"] = pd.to_datetime(charter["fixture_date"]).dt.strftime("%Y-%m-%d")
        charter = charter.drop_duplicates(subset=["fixture_date", "vessel_class", "route"])
        charter.to_sql("chartering", engine, if_exists="replace", index=False)
        print(f"  ✓ chartering: {len(charter)} rows ingested into database")

if __name__ == "__main__":
    print("Starting preprocessing...")
    preprocess_freight_rates()
    preprocess_vessel_data()
    preprocess_port_data()
    preprocess_ais_data()
    preprocess_cargo_demand()
    preprocess_economic_indicators()
    preprocess_weather_data()
    preprocess_chartering_data()
    print("✅ Preprocessing complete!")
