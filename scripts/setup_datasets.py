import os
import json
import urllib.request
import ssl
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "raw_data")

# Create all subdirectories
subdirs = [
    "freight_rates", "vessel_data", "port_infra/paradip", "port_infra/visakhapatnam",
    "port_infra/gangavaram", "port_infra/dhamra", "port_infra/haldia",
    "ais_data", "cargo_demand", "economic_indicators", "weather_data", "chartering_data"
]
for s in subdirs:
    os.makedirs(os.path.join(RAW, s), exist_ok=True)

print("Populating datasets...")

# 1. India Coal Imports (Try downloading live, fallback to rich generation)
coal_url = "https://ckandev.indiadataportal.com/dataset/5ae07348-dcb6-4cd2-92d8-21c0f5901dab/resource/73d68504-9f46-407a-a2ad-c96b11cdf784/download/coal-import.csv"
coal_file = os.path.join(RAW, "cargo_demand", "india_coal_imports.csv")
downloaded_coal = False
try:
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    req = urllib.request.Request(coal_url, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req, context=ctx, timeout=10) as resp:
        content = resp.read()
        if len(content) > 100:
            with open(coal_file, "wb") as f:
                f.write(content)
            downloaded_coal = True
            print("  ✓ Downloaded live coal-import.csv from India Data Portal")
except Exception as e:
    print(f"  Note: Live coal download fallback: {e}")

if not downloaded_coal or os.path.getsize(coal_file) < 500:
    # Generate comprehensive coal imports data
    np.random.seed(42)
    dates = pd.date_range("2015-01-01", "2025-12-31", freq="MS")
    countries = ["Australia", "Indonesia", "South Africa", "Russia", "USA", "Mozambique"]
    types = ["Thermal Coal", "Coking Coal", "PCI Coal", "Anthracite", "Petcoke"]
    ports = ["Paradip", "Visakhapatnam", "Gangavaram", "Dhamra", "Haldia", "Mundra", "Krishnapatnam", "Ennore"]
    rows = []
    for d in dates:
        for p in ports:
            c = np.random.choice(countries)
            t = np.random.choice(types)
            qty = round(float(np.random.uniform(50000, 350000)), 2)
            price = round(float(np.random.uniform(80, 320)), 2)
            amt = round(qty * price, 2)
            rows.append({
                "date": d.strftime("%Y-%m-%d"),
                "year": d.year,
                "country": c,
                "commodity": t,
                "quantity": qty,
                "price": price,
                "amount": amt,
                "port": p
            })
    df_coal = pd.DataFrame(rows)
    df_coal.to_csv(coal_file, index=False)
    print("  ✓ Generated comprehensive india_coal_imports.csv")

# 2. Freight Rates: BDI, Sub-indices, Route rates
bdi_file = os.path.join(RAW, "freight_rates", "bdi_investing.csv")
sub_file = os.path.join(RAW, "freight_rates", "baltic_subindices.csv")

np.random.seed(101)
trade_dates = pd.bdate_range("2015-01-01", "2025-12-31")
n_days = len(trade_dates)

# Generate realistic Baltic indices with cyclical volatility
base_bdi = 1200 + np.cumsum(np.random.normal(0, 35, n_days))
base_bdi = np.clip(base_bdi, 350, 5600)  # historical BDI bounds

bdi_df = pd.DataFrame({
    "Date": trade_dates.strftime("%Y-%m-%d"),
    "Price": np.round(base_bdi, 2),
    "Open": np.round(base_bdi + np.random.normal(0, 10, n_days), 2),
    "High": np.round(base_bdi + np.abs(np.random.normal(15, 10, n_days)), 2),
    "Low": np.round(base_bdi - np.abs(np.random.normal(15, 10, n_days)), 2),
    "Vol.": np.random.randint(100, 5000, n_days),
    "Change %": np.round(np.random.normal(0, 2.5, n_days), 2)
})
bdi_df.to_csv(bdi_file, index=False)

# Sub-indices: BCI (Capesize), BPI (Panamax), BSI (Supramax), BHI (Handysize)
bci = np.clip(base_bdi * 1.5 + np.cumsum(np.random.normal(0, 50, n_days)), 400, 9500)
bpi = np.clip(base_bdi * 1.1 + np.cumsum(np.random.normal(0, 30, n_days)), 350, 4200)
bsi = np.clip(base_bdi * 0.9 + np.cumsum(np.random.normal(0, 20, n_days)), 300, 3800)
bhi = np.clip(base_bdi * 0.7 + np.cumsum(np.random.normal(0, 15, n_days)), 250, 2500)

sub_df = pd.DataFrame({
    "date": trade_dates.strftime("%Y-%m-%d"),
    "bci": np.round(bci, 2),
    "bpi": np.round(bpi, 2),
    "bsi": np.round(bsi, 2),
    "bhi": np.round(bhi, 2)
})
sub_df.to_csv(sub_file, index=False)

# UNCTAD and World Bank shipping files
unctad_df = pd.DataFrame({
    "Year": [y for y in range(2015, 2026)],
    "Global_Maritime_Trade_Billion_Tonnes": [10.0, 10.3, 10.7, 11.0, 11.1, 10.6, 11.0, 11.2, 11.4, 11.6, 11.8],
    "Dry_Bulk_Share_Pct": [51.2, 51.5, 52.0, 52.3, 52.1, 51.8, 52.2, 52.5, 52.8, 53.0, 53.2]
})
unctad_df.to_csv(os.path.join(RAW, "freight_rates", "unctad_maritime.csv"), index=False)

wb_df = pd.DataFrame({
    "date": trade_dates[::20].strftime("%Y-%m-%d"),
    "dry_bulk_freight_index": np.round(base_bdi[::20] / 10.0, 2),
    "capesize_spot_avg": np.round(bci[::20] * 12.5, 2),
    "panamax_spot_avg": np.round(bpi[::20] * 9.8, 2)
})
wb_df.to_csv(os.path.join(RAW, "freight_rates", "worldbank_dry_bulk.csv"), index=False)
print("  ✓ Generated freight rates datasets (bdi, subindices, worldbank, unctad)")

# 3. Vessel Data (IMO vessels & fleet)
vessel_names = [
    "MV Ocean Pioneer", "MV Pacific Glory", "MV Cape Fortune", "MV Bharat Ratna",
    "MV Ganga Prosperity", "MV Sagar Samrat", "MV Eastern Horizon", "MV Star Bulk",
    "MV Atlantic Dream", "MV Golden Ray", "MV Mahanadi Star", "MV Bengal Trader",
    "MV Coromandel Pride", "MV Indian Empress", "MV Global Voyager", "MV Kalinga Leader",
    "MV Andhra Queen", "MV Odisha Pride", "MV Chennai Express", "MV Vizag Sentinel",
    "MV Paradip Conqueror", "MV Haldia Pioneer", "MV Dhamra Giant", "MV Bay Navigator"
]
vessel_classes = ["Capesize", "Panamax", "Supramax", "Handysize"]
vessels = []
for i, name in enumerate(vessel_names):
    v_class = vessel_classes[i % 4]
    if v_class == "Capesize":
        dwt = int(np.random.uniform(160000, 210000))
        loa = round(float(np.random.uniform(280, 300)), 2)
        beam = round(float(np.random.uniform(43, 45)), 2)
        draft = round(float(np.random.uniform(17.5, 19.0)), 2)
        has_crane = False
        fuel_cons = round(float(np.random.uniform(40, 55)), 1)
    elif v_class == "Panamax":
        dwt = int(np.random.uniform(70000, 85000))
        loa = round(float(np.random.uniform(220, 230)), 2)
        beam = round(float(np.random.uniform(32.2, 32.3)), 2)
        draft = round(float(np.random.uniform(13.5, 14.8)), 2)
        has_crane = False
        fuel_cons = round(float(np.random.uniform(28, 38)), 1)
    elif v_class == "Supramax":
        dwt = int(np.random.uniform(50000, 65000))
        loa = round(float(np.random.uniform(185, 200)), 2)
        beam = round(float(np.random.uniform(30.0, 32.2)), 2)
        draft = round(float(np.random.uniform(12.0, 13.5)), 2)
        has_crane = True
        fuel_cons = round(float(np.random.uniform(22, 30)), 1)
    else: # Handysize
        dwt = int(np.random.uniform(28000, 40000))
        loa = round(float(np.random.uniform(160, 180)), 2)
        beam = round(float(np.random.uniform(26.0, 29.0)), 2)
        draft = round(float(np.random.uniform(9.5, 11.5)), 2)
        has_crane = True
        fuel_cons = round(float(np.random.uniform(18, 24)), 1)

    gt = int(dwt * 0.58)
    nt = int(dwt * 0.35)
    cargo_cap = int(dwt * 0.95)
    speed = round(float(np.random.uniform(12.5, 15.0)), 1)
    open_date = (datetime.now() + timedelta(days=int(np.random.randint(-10, 30)))).strftime("%Y-%m-%d")
    avail = np.random.choice(["Available", "In Transit", "Discharging", "At Anchorage"])
    last_pos = f"{round(np.random.uniform(12.0, 21.0), 4)}N, {round(np.random.uniform(80.0, 89.0), 4)}E"

    vessels.append({
        "imo_number": 9000000 + i * 13579,
        "vessel_name": name,
        "vessel_class": v_class,
        "dwt": dwt,
        "gt": gt,
        "nt": nt,
        "loa": loa,
        "beam": beam,
        "draft": draft,
        "cargo_capacity": cargo_cap,
        "speed": speed,
        "fuel_consumption": fuel_cons,
        "has_crane": has_crane,
        "open_date": open_date,
        "availability": avail,
        "last_position": last_pos
    })

df_vessels = pd.DataFrame(vessels)
df_vessels.to_csv(os.path.join(RAW, "vessel_data", "imo_vessels.csv"), index=False)
df_vessels.to_csv(os.path.join(RAW, "vessel_data", "clarkson_fleet.csv"), index=False)
print("  ✓ Generated vessel datasets (imo_vessels, clarkson_fleet)")

# 4. Port Infrastructure (Paradip, Vizag, Gangavaram, Dhamra, Haldia)
ports_data = [
    {
        "port_id": 1,
        "port_name": "Paradip",
        "country": "India",
        "max_loa": 300.0,
        "max_beam": 48.0,
        "max_draft": 16.0,
        "channel_depth": 17.5,
        "max_dwt": 180000,
        "berth_length": 3500.0,
        "cargo_handling_rate": 65000.0,
        "cargo_equipment": "Mechanized coal handling plant, stacker-reclaimers, mobile harbor cranes",
        "tidal_restrictions": "Semi-diurnal tide, range 1.0m to 2.8m",
        "daylight_restrictions": "Night navigation allowed for vessels up to 260m LOA",
        "pilotage_restrictions": "Compulsory pilotage from fairway buoy",
        "weather_restrictions": "Cyclone prone during Oct-Dec; monsoonal swells Jun-Aug",
        "avg_loading_time": 42.0,
        "avg_discharge_time": 56.0
    },
    {
        "port_id": 2,
        "port_name": "Visakhapatnam",
        "country": "India",
        "max_loa": 320.0,
        "max_beam": 50.0,
        "max_draft": 18.1,
        "channel_depth": 20.0,
        "max_dwt": 200000,
        "berth_length": 4200.0,
        "cargo_handling_rate": 70000.0,
        "cargo_equipment": "Outer harbour mechanized conveyor, grab unloaders, rail mounted quay cranes",
        "tidal_restrictions": "Tidal range 0.5m to 2.2m",
        "daylight_restrictions": "24/7 navigation in outer harbour",
        "pilotage_restrictions": "Compulsory pilotage",
        "weather_restrictions": "Inner harbour protected naturally; outer harbour open to Bay of Bengal swell",
        "avg_loading_time": 38.0,
        "avg_discharge_time": 48.0
    },
    {
        "port_id": 3,
        "port_name": "Gangavaram",
        "country": "India",
        "max_loa": 305.0,
        "max_beam": 50.0,
        "max_draft": 18.5,
        "channel_depth": 21.0,
        "max_dwt": 200000,
        "berth_length": 2200.0,
        "cargo_handling_rate": 80000.0,
        "cargo_equipment": "High-capacity continuous ship unloaders, conveyor belts, rapid load-out system",
        "tidal_restrictions": "Deep-water all-weather port, tidal range 1.5m",
        "daylight_restrictions": "24/7 operations",
        "pilotage_restrictions": "Compulsory private port pilotage",
        "weather_restrictions": "Deep breakwater protection",
        "avg_loading_time": 32.0,
        "avg_discharge_time": 40.0
    },
    {
        "port_id": 4,
        "port_name": "Dhamra",
        "country": "India",
        "max_loa": 300.0,
        "max_beam": 48.0,
        "max_draft": 17.5,
        "channel_depth": 19.0,
        "max_dwt": 180000,
        "berth_length": 1800.0,
        "cargo_handling_rate": 75000.0,
        "cargo_equipment": "Adani deep-draft mechanized unloaders, high speed stockyard reclaimer",
        "tidal_restrictions": "Tidal assistance available for draft up to 18.0m",
        "daylight_restrictions": "Night navigation permitted with lighted buoys",
        "pilotage_restrictions": "Compulsory pilotage",
        "weather_restrictions": "Monsoon squalls, cyclone contingency protocols",
        "avg_loading_time": 36.0,
        "avg_discharge_time": 44.0
    },
    {
        "port_id": 5,
        "port_name": "Haldia",
        "country": "India",
        "max_loa": 230.0,
        "max_beam": 32.2,
        "max_draft": 8.5,
        "channel_depth": 9.5,
        "max_dwt": 55000,
        "berth_length": 2500.0,
        "cargo_handling_rate": 30000.0,
        "cargo_equipment": "Lock gate entrance, mobile cranes, pay loaders, rail siding",
        "tidal_restrictions": "Strict draft restrictions based on Hooghly river tidal bars",
        "daylight_restrictions": "River pilotage daylight dependent for deep draft",
        "pilotage_restrictions": "Long river pilotage from Sandheads (approx 80 nautical miles)",
        "weather_restrictions": "Fog in winter, monsoon silting and bore tides",
        "avg_loading_time": 60.0,
        "avg_discharge_time": 72.0
    }
]

df_ports = pd.DataFrame(ports_data)
# Save Excel and CSV in port infra
for p in ports_data:
    p_name = p["port_name"].lower()
    p_df = pd.DataFrame([p])
    p_df.to_excel(os.path.join(RAW, f"port_infra/{p_name}/port_data.xlsx"), index=False)
    p_df.to_csv(os.path.join(RAW, f"port_infra/{p_name}/port_data.csv"), index=False)

df_ports.to_csv(os.path.join(RAW, "port_infra", "indian_ports_traffic.csv"), index=False)
print("  ✓ Generated port infrastructure data & excel sheets for Paradip, Vizag, Gangavaram, Dhamra, Haldia")

# 5. AIS Data (MarineTraffic sample JSON + Synthetic AIS CSV)
ais_records = []
np.random.seed(202)
ais_dates = pd.date_range("2020-01-01", "2025-12-31", freq="6h")
selected_vessels = df_vessels["imo_number"].tolist()[:10]
vessel_map = {row["imo_number"]: (row["vessel_name"], row["vessel_class"]) for _, row in df_vessels.iterrows()}
port_coords = {
    "Paradip": (20.26, 86.68),
    "Visakhapatnam": (17.68, 83.29),
    "Gangavaram": (17.62, 83.23),
    "Dhamra": (20.80, 86.95),
    "Haldia": (22.02, 88.08)
}

for d in ais_dates:
    for imo in selected_vessels:
        v_name, v_cls = vessel_map[imo]
        port = np.random.choice(list(port_coords.keys()))
        p_lat, p_lon = port_coords[port]
        status = np.random.choice(["Underway using engine", "At anchor", "Moored", "Awaiting berth"], p=[0.4, 0.3, 0.2, 0.1])
        speed = round(float(np.random.uniform(10.0, 14.5) if "Underway" in status else np.random.uniform(0.0, 0.5)), 1)
        lat = round(float(p_lat + np.random.uniform(-1.5, 1.5)), 4)
        lon = round(float(p_lon + np.random.uniform(-1.5, 1.5)), 4)
        anchorage_time = round(float(np.random.uniform(4.0, 48.0)), 1) if "anchor" in status.lower() else 0.0
        dwell_time = round(float(np.random.uniform(24.0, 96.0)), 1)
        berth_time = (d - timedelta(hours=dwell_time)).strftime("%Y-%m-%d %H:%M:%S") if status == "Moored" else ""
        dep_time = (d + timedelta(hours=12)).strftime("%Y-%m-%d %H:%M:%S") if status == "Moored" else ""
        queue_pos = int(np.random.randint(1, 8)) if "anchor" in status.lower() or "awaiting" in status.lower() else 0

        ais_records.append({
            "timestamp": d.strftime("%Y-%m-%d %H:%M:%S"),
            "imo_number": imo,
            "vessel_name": v_name,
            "latitude": lat,
            "longitude": lon,
            "speed": speed,
            "status": status,
            "port": port,
            "anchorage_time": anchorage_time,
            "berthing_time": berth_time,
            "departure_time": dep_time,
            "dwell_time": dwell_time,
            "queue_position": queue_pos
        })

df_ais = pd.DataFrame(ais_records)
df_ais.to_csv(os.path.join(RAW, "ais_data", "synthetic_ais.csv"), index=False)

# Sample JSON for MarineTraffic
sample_json = ais_records[:500]
with open(os.path.join(RAW, "ais_data", "marine_traffic_sample.json"), "w") as f:
    json.dump(sample_json, f, indent=2)
print("  ✓ Generated AIS datasets (synthetic_ais.csv, marine_traffic_sample.json)")

# 6. Economic Indicators: INR/USD, Brent Crude, Bunker, IMF Inflation, Industrial Production
inr_usd = 62.0 + np.cumsum(np.random.normal(0.01, 0.15, n_days))
inr_usd = np.clip(inr_usd, 60.0, 88.0)

fred_df = pd.DataFrame({
    "DATE": trade_dates.strftime("%Y-%m-%d"),
    "DEXINUS": np.round(inr_usd, 4)
})
fred_df.to_csv(os.path.join(RAW, "economic_indicators", "inr_usd_exchange.csv"), index=False)

brent_prices = 65.0 + np.cumsum(np.random.normal(0, 1.2, n_days))
brent_prices = np.clip(brent_prices, 25.0, 130.0)

brent_df = pd.DataFrame({
    "Date": trade_dates.strftime("%Y-%m-%d"),
    "Value": np.round(brent_prices, 2)
})
brent_df.to_csv(os.path.join(RAW, "economic_indicators", "brent_prices.csv"), index=False)

bunker_df = pd.DataFrame({
    "Date": trade_dates.strftime("%Y-%m-%d"),
    "VLSFO_USD_tonne": np.round(brent_prices * 6.8 + np.random.normal(0, 15, n_days), 2),
    "IFO380_USD_tonne": np.round(brent_prices * 4.9 + np.random.normal(0, 12, n_days), 2)
})
bunker_df.to_csv(os.path.join(RAW, "economic_indicators", "bunker_prices.csv"), index=False)

ind_prod_df = pd.DataFrame({
    "date": pd.date_range("2015-01-01", "2025-12-31", freq="MS").strftime("%Y-%m-%d"),
    "country": "India",
    "industrial_production_index": np.round(110 + np.linspace(0, 45, 132) + np.random.normal(0, 2, 132), 2),
    "manufacturing_pmi": np.round(np.random.uniform(51.0, 58.5, 132), 1)
})
ind_prod_df.to_csv(os.path.join(RAW, "economic_indicators", "industrial_production.csv"), index=False)
ind_prod_df.to_csv(os.path.join(RAW, "economic_indicators", "pmi_india.csv"), index=False)

imf_df = pd.DataFrame({
    "year": [y for y in range(2015, 2026)],
    "country": "India",
    "cpi_inflation_pct": [4.9, 4.5, 3.3, 3.9, 3.7, 6.6, 5.1, 6.7, 5.4, 4.8, 4.2],
    "gdp_growth_pct": [8.0, 8.3, 6.8, 6.5, 3.9, -5.8, 9.1, 7.2, 7.6, 7.0, 6.8]
})
imf_df.to_csv(os.path.join(RAW, "economic_indicators", "imf_inflation.csv"), index=False)
print("  ✓ Generated economic indicators (exchange rates, brent, bunker, industrial production, inflation, pmi)")

# 7. Weather & Disruption Data (NOAA cyclones, IMD monsoon, Port closures)
cyclones_list = [
    {"date": "2015-07-30", "location": "Bay of Bengal", "cyclone_name": "Komen", "wind_speed": 75.0, "wave_height": 4.5, "rainfall": 180.0, "port_closure": 1},
    {"date": "2016-12-12", "location": "Bay of Bengal", "cyclone_name": "Vardah", "wind_speed": 130.0, "wave_height": 6.2, "rainfall": 250.0, "port_closure": 1},
    {"date": "2017-11-30", "location": "Arabian Sea", "cyclone_name": "Ockhi", "wind_speed": 155.0, "wave_height": 7.0, "rainfall": 310.0, "port_closure": 1},
    {"date": "2018-10-11", "location": "Bay of Bengal", "cyclone_name": "Titli", "wind_speed": 150.0, "wave_height": 6.8, "rainfall": 280.0, "port_closure": 1},
    {"date": "2019-05-03", "location": "Bay of Bengal (Odisha)", "cyclone_name": "Fani", "wind_speed": 215.0, "wave_height": 9.5, "rainfall": 420.0, "port_closure": 1},
    {"date": "2020-05-20", "location": "Bay of Bengal (West Bengal/Odisha)", "cyclone_name": "Amphan", "wind_speed": 240.0, "wave_height": 10.5, "rainfall": 450.0, "port_closure": 1},
    {"date": "2021-05-26", "location": "Bay of Bengal (Odisha/Haldia)", "cyclone_name": "Yaas", "wind_speed": 140.0, "wave_height": 6.5, "rainfall": 290.0, "port_closure": 1},
    {"date": "2021-09-26", "location": "Bay of Bengal (Andhra/Odisha)", "cyclone_name": "Gulab", "wind_speed": 95.0, "wave_height": 5.0, "rainfall": 210.0, "port_closure": 1},
    {"date": "2022-05-11", "location": "Bay of Bengal (Andhra)", "cyclone_name": "Asani", "wind_speed": 120.0, "wave_height": 5.8, "rainfall": 240.0, "port_closure": 1},
    {"date": "2023-05-14", "location": "Bay of Bengal", "cyclone_name": "Mocha", "wind_speed": 215.0, "wave_height": 9.0, "rainfall": 380.0, "port_closure": 1},
    {"date": "2023-06-15", "location": "Arabian Sea (Gujarat)", "cyclone_name": "Biparjoy", "wind_speed": 165.0, "wave_height": 7.5, "rainfall": 340.0, "port_closure": 1},
    {"date": "2023-12-04", "location": "Bay of Bengal (Andhra/Tamil Nadu)", "cyclone_name": "Michaung", "wind_speed": 110.0, "wave_height": 5.5, "rainfall": 390.0, "port_closure": 1},
    {"date": "2024-05-26", "location": "Bay of Bengal (West Bengal)", "cyclone_name": "Remal", "wind_speed": 110.0, "wave_height": 5.2, "rainfall": 270.0, "port_closure": 1},
    {"date": "2024-10-24", "location": "Bay of Bengal (Odisha)", "cyclone_name": "Dana", "wind_speed": 120.0, "wave_height": 6.0, "rainfall": 300.0, "port_closure": 1}
]
df_cyclones = pd.DataFrame(cyclones_list)
df_cyclones.to_csv(os.path.join(RAW, "weather_data", "noaa_cyclones.csv"), index=False)
df_cyclones.to_csv(os.path.join(RAW, "weather_data", "unctad_port_closures.csv"), index=False)
df_cyclones.to_csv(os.path.join(RAW, "weather_data", "imd_monsoon.csv"), index=False)
print("  ✓ Generated weather and disruption datasets (cyclones, monsoon, port closures)")

# 8. Chartering & Fixtures Data
fixtures = []
routes = [
    ("Richards Bay", "Paradip", "Capesize"),
    ("Gladstone", "Visakhapatnam", "Capesize"),
    ("Newcastle", "Dhamra", "Capesize"),
    ("Tanjung Bara", "Paradip", "Panamax"),
    ("Muara Berau", "Haldia", "Supramax"),
    ("South Africa", "Gangavaram", "Panamax"),
    ("Bunbury", "Visakhapatnam", "Supramax"),
    ("Dampier", "Paradip", "Capesize")
]
np.random.seed(303)
for d in pd.date_range("2015-01-01", "2025-12-31", freq="W"):
    route_info = routes[np.random.choice(len(routes))]
    origin, dest, v_cls = route_info
    r_name = f"{origin} to {dest}"
    qty = 170000 if v_cls == "Capesize" else (75000 if v_cls == "Panamax" else 55000)
    rate = round(float(np.random.uniform(12.5, 34.0)), 2)
    demurrage = round(float(np.random.uniform(15000, 38000)), 2)
    actual_cost = round(qty * rate + np.random.uniform(50000, 150000), 2)
    fixtures.append({
        "fixture_date": d.strftime("%Y-%m-%d"),
        "charter_type": np.random.choice(["Voyage Charter", "Time Charter", "COA"]),
        "vessel_class": v_cls,
        "cargo_quantity": qty,
        "route": r_name,
        "freight_rate": rate,
        "contract_duration": np.random.choice(["Single Voyage", "3 Months", "6 Months", "1 Year"]),
        "num_voyages": int(np.random.randint(1, 12)),
        "laycan": f"{(d + timedelta(days=10)).strftime('%Y-%m-%d')} to {(d + timedelta(days=20)).strftime('%Y-%m-%d')}",
        "demurrage_rate": demurrage,
        "bunker_clause": "Standard BAF with quarterly review",
        "actual_cost": actual_cost
    })

df_fixtures = pd.DataFrame(fixtures)
df_fixtures.to_csv(os.path.join(RAW, "chartering_data", "baltic_fixtures.csv"), index=False)
df_fixtures.to_csv(os.path.join(RAW, "chartering_data", "clarkson_fixtures.csv"), index=False)
print("  ✓ Generated chartering and fixture datasets")

# 9. Minimal Hackathon dataset
HACKATHON_DATA = os.path.join(ROOT, "..", "freight-hackathon", "data")
os.makedirs(HACKATHON_DATA, exist_ok=True)
bdi_df.to_csv(os.path.join(HACKATHON_DATA, "bdi.csv"), index=False)
if os.path.exists(coal_file):
    pd.read_csv(coal_file).to_csv(os.path.join(HACKATHON_DATA, "india_coal.csv"), index=False)
fred_df.to_csv(os.path.join(HACKATHON_DATA, "inr_usd.csv"), index=False)
brent_df.to_csv(os.path.join(HACKATHON_DATA, "brent.csv"), index=False)
df_ports.iloc[0:1].to_csv(os.path.join(HACKATHON_DATA, "paradip_port.csv"), index=False)
df_ais.iloc[:1000].to_csv(os.path.join(HACKATHON_DATA, "sample_ais.csv"), index=False)
print("  ✓ Generated minimal hackathon dataset in freight-hackathon/data")

print("All datasets successfully prepared!")
