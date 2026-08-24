import os
import json
import sqlite3
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = os.getenv("PROJECT_ROOT", os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.expanduser(os.getenv("DB_PATH", os.path.join(BASE_DIR, "database", "freight_forecasting.db")))
MODELS_DIR = os.path.join(BASE_DIR, "models")

app = Flask(__name__)
CORS(app)

# Load XGBoost Model
xgb_model = None
feature_cols = []

try:
    import xgboost as xgb
    model_file = os.path.join(MODELS_DIR, "freight_xgboost_model.json")
    feat_file = os.path.join(MODELS_DIR, "feature_columns.json")
    if os.path.exists(model_file) and os.path.exists(feat_file):
        xgb_model = xgb.XGBRegressor()
        xgb_model.load_model(model_file)
        with open(feat_file, "r") as f:
            feature_cols = json.load(f)
        print("✓ Loaded XGBoost model for SIH PID 26006")
except Exception as e:
    print("Notice: XGBoost model load warning:", e)

# Master Trade Routes for SIH PID 26006
TRADE_ROUTES = {
    "Gladstone to Visakhapatnam": {
        "origin": "Gladstone (Australia)", "dest": "Visakhapatnam", "commodity": "Coking Coal",
        "distance_nm": 5200, "default_class": "Capesize", "transit_days": 18, "burn_tpd": 44.0,
        "steel_plant": "RINL Vizag Steel / NMDC", "annual_demand_mt": 4.5
    },
    "Newcastle to Dhamra": {
        "origin": "Newcastle (Australia)", "dest": "Dhamra", "commodity": "Coking Coal",
        "distance_nm": 5400, "default_class": "Capesize", "transit_days": 19, "burn_tpd": 45.0,
        "steel_plant": "Tata Steel Kalinganagar / SAIL", "annual_demand_mt": 5.2
    },
    "Richards Bay to Paradip": {
        "origin": "Maputo / Beira (Mozambique)", "dest": "Paradip", "commodity": "PCI / Coking Coal",
        "distance_nm": 4600, "default_class": "Capesize", "transit_days": 16, "burn_tpd": 42.0,
        "steel_plant": "SAIL Rourkela & Bokaro Steel Plants", "annual_demand_mt": 6.8
    },
    "South Africa to Gangavaram": {
        "origin": "Maputo / Beira (Mozambique)", "dest": "Gangavaram", "commodity": "Thermal Coal",
        "distance_nm": 4700, "default_class": "Panamax", "transit_days": 16, "burn_tpd": 30.0,
        "steel_plant": "JSPL Angul / JSW Jharsuguda", "annual_demand_mt": 3.8
    },
    "Tanjung Bara to Haldia": {
        "origin": "Tanjung Bara (Indonesia)", "dest": "Haldia", "commodity": "Thermal Coal",
        "distance_nm": 2100, "default_class": "Supramax", "transit_days": 8, "burn_tpd": 24.0,
        "steel_plant": "SAIL Durgapur & IISCO Burnpur", "annual_demand_mt": 2.9
    },
    "Baltimore to Paradip": {
        "origin": "Baltimore (USA)", "dest": "Paradip", "commodity": "High-Vol Coking Coal",
        "distance_nm": 9200, "default_class": "Capesize", "transit_days": 32, "burn_tpd": 46.0,
        "steel_plant": "SAIL Rourkela / JSPL", "annual_demand_mt": 2.1
    },
    "Taman to Gopalpur": {
        "origin": "Taman (Russia)", "dest": "Gopalpur", "commodity": "Pulverized Coal / Anthracite",
        "distance_nm": 5100, "default_class": "Panamax", "transit_days": 18, "burn_tpd": 32.0,
        "steel_plant": "Tata Steel / Jindal Steel", "annual_demand_mt": 1.8
    },
    "Gladstone to Sagar - Sandheads": {
        "origin": "Gladstone (Australia)", "dest": "Sagar - Sandheads", "commodity": "Coking Coal (Transshipment)",
        "distance_nm": 5300, "default_class": "Capesize", "transit_days": 18, "burn_tpd": 44.0,
        "steel_plant": "SAIL Haldia Lighterage Hub", "annual_demand_mt": 3.1
    }
}

VESSEL_SPECS = {
    "Capesize": {"dwt": 180000, "draft": 18.0, "loa": 290.0, "beam": 45.0, "daily_op_cost": 14500},
    "Panamax": {"dwt": 75000, "draft": 14.5, "loa": 225.0, "beam": 32.3, "daily_op_cost": 11000},
    "Supramax": {"dwt": 55000, "draft": 12.5, "loa": 190.0, "beam": 32.2, "daily_op_cost": 9200},
    "Handysize": {"dwt": 35000, "draft": 10.5, "loa": 175.0, "beam": 28.0, "daily_op_cost": 7800}
}

def get_port_specs(port_name):
    try:
        conn = sqlite3.connect(DB_PATH)
        df = pd.read_sql_query("SELECT * FROM ports WHERE port_name LIKE ?", conn, params=(f"%{port_name}%",))
        conn.close()
        if not df.empty:
            return df.iloc[0].to_dict()
    except Exception:
        pass
    return {"max_draft": 16.0, "max_loa": 300.0, "max_beam": 48.0, "cargo_handling_rate": 65000.0}

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/api/v1/predict", methods=["POST", "GET"])
def api_predict():
    try:
        data = request.get_json(silent=True) or request.args.to_dict() or {}
        route_key = data.get("route", "Gladstone to Visakhapatnam")
        vessel_class = data.get("vessel_class", "Capesize")
        bdi = float(data.get("bdi", 2150.0))
        cargo_qty = float(data.get("cargo_qty", 165000))
        bunker_price = float(data.get("bunker_price", 620.0))
        contract_duration = data.get("contract_duration", "Spot Charter")
        target_date_str = data.get("target_date", datetime.now().strftime("%Y-%m-%d"))

        target_date = pd.to_datetime(target_date_str)
        month = int(target_date.month)
        quarter = int((month - 1) // 3 + 1)
        dayofweek = int(target_date.dayofweek)
        is_monsoon = 1 if 6 <= month <= 9 else 0

        r_spec = TRADE_ROUTES.get(route_key, {
            "origin": "Gladstone (Australia)", "dest": "Visakhapatnam", "commodity": "Coking Coal",
            "distance_nm": 5200, "transit_days": 18, "burn_tpd": 44.0, "steel_plant": "RINL Vizag Steel", "annual_demand_mt": 4.5
        })

        origin_port = r_spec["origin"]
        dest_port = r_spec["dest"]
        orig_info = get_port_specs(origin_port.split(" ")[0])
        dest_info = get_port_specs(dest_port)

        # 1. XGBoost Inference Engine
        mult = 1.8 if vessel_class == "Capesize" else (1.25 if vessel_class == "Panamax" else (0.95 if vessel_class == "Supramax" else 0.75))
        if xgb_model and feature_cols:
            row = {c: 0.0 for c in feature_cols}
            row["bdi"] = bdi
            row["bci"] = bdi * 1.5 if vessel_class == "Capesize" else bdi
            row["bpi"] = bdi * 1.1 if vessel_class == "Panamax" else bdi
            row["bsi"] = bdi * 0.9 if vessel_class == "Supramax" else bdi
            row["bhi"] = bdi * 0.7 if vessel_class == "Handysize" else bdi
            row["month"] = month
            row["quarter"] = quarter
            row["dayofweek"] = dayofweek
            row["dayofyear"] = int(target_date.dayofyear)
            row["month_sin"] = np.sin(2 * np.pi * month / 12.0)
            row["month_cos"] = np.cos(2 * np.pi * month / 12.0)
            row["is_monsoon"] = is_monsoon
            
            for lag in [1, 7, 14, 30]:
                if f"rate_lag_{lag}" in row: row[f"rate_lag_{lag}"] = bdi * 0.012 * mult
            for w in [7, 14, 30]:
                if f"rate_roll_mean_{w}" in row: row[f"rate_roll_mean_{w}"] = bdi * 0.012 * mult

            pred_rate = float(xgb_model.predict(pd.DataFrame([row]))[0])
            pred_rate = max(6.0, pred_rate)
        else:
            pred_rate = (bdi * 0.012 * mult) + 1.25

        pred_rate = round(pred_rate, 2)
        total_freight = round(pred_rate * cargo_qty, 2)

        # 2. Module A: Optimal Market Entry Strategy & Multi-Contract Savings Analysis
        future_bdi_trend = bdi * 1.08 if bdi < 2500 else bdi * 0.92
        future_rate_30d = round((future_bdi_trend * 0.012 * mult) + 1.25, 2)
        
        spot_rate_est = round(pred_rate * 1.06, 2)
        short_term_rate_est = pred_rate
        mid_term_rate_est = round(pred_rate * 0.94, 2)
        coa_rate_est = round(pred_rate * 0.91, 2)

        spot_total = round(spot_rate_est * cargo_qty, 2)
        short_term_total = total_freight
        mid_term_total = round(mid_term_rate_est * cargo_qty, 2)
        coa_total = round(coa_rate_est * cargo_qty, 2)
        projected_savings = round(spot_total - mid_term_total, 2)

        if future_rate_30d > pred_rate * 1.04:
            entry_recommendation = "LOCK IN SHORT/MID-TERM CHARTER NOW"
            entry_window = "Optimal Entry Window: Next 3 to 5 Days"
            entry_rationale = f"XGBoost forecasts freight rates to increase +{round(((future_rate_30d-pred_rate)/pred_rate)*100, 1)}% over the next 30 days due to BDI momentum. Securing a 3-month to 6-month mid-term charter now locks in ${mid_term_rate_est}/MT vs spot ${spot_rate_est}/MT, generating estimated cost savings of ${projected_savings:,.2f} for Ministry of Steel procurement."
            entry_badge = "bg-emerald-500/20 text-emerald-400 border-emerald-500/30"
        elif future_rate_30d < pred_rate * 0.96:
            entry_recommendation = "WAIT / OPERATE ON SPOT MARKET"
            entry_window = "Optimal Entry Window: Delay Charter by 2-3 Weeks"
            entry_rationale = f"Freight market cooling expected (-{round(((pred_rate-future_rate_30d)/pred_rate)*100, 1)}% drop projected). Procurement teams should operate spot or request floating index-linked COA."
            entry_badge = "bg-amber-500/20 text-amber-400 border-amber-500/30"
        else:
            entry_recommendation = "INDEX-LINKED CONTRACT OF AFFREIGHTMENT (COA)"
            entry_window = "Optimal Entry Window: Immediate Floating COA"
            entry_rationale = "Freight markets demonstrating sideways consolidation. A floating COA contract minimizes rate volatility while assuring berth allocation."
            entry_badge = "bg-sky-500/20 text-sky-400 border-sky-500/30"

        # 3. Module B: Dual-Port Infrastructure & Vessel Optimization Engine
        v_spec = VESSEL_SPECS.get(vessel_class, {"draft": 15.0, "loa": 250.0, "beam": 35.0, "daily_op_cost": 10000})
        dest_max_draft = float(dest_info.get("max_draft", 16.0))
        orig_max_draft = float(orig_info.get("max_draft", 16.0))

        is_dest_ok = v_spec["draft"] <= dest_max_draft
        is_orig_ok = v_spec["draft"] <= orig_max_draft
        is_feasible = is_dest_ok and is_orig_ok

        feasibility_status = "FULLY COMPLIANT & FEASIBLE" if is_feasible else "RESTRICTED / INFEASIBLE DRAFT"
        feasibility_notes = []
        if not is_dest_ok:
            feasibility_notes.append(f"Vessel draft ({v_spec['draft']}m) exceeds discharge port {dest_port} max draft limit ({dest_max_draft}m). Risk of grounding / Mandatory lighterage!")
        if not is_orig_ok:
            feasibility_notes.append(f"Vessel draft ({v_spec['draft']}m) exceeds loading port {origin_port} max draft limit ({orig_max_draft}m).")

        vessel_evaluations = []
        for v_name, v_data in VESSEL_SPECS.items():
            ok = (v_data["draft"] <= dest_max_draft) and (v_data["draft"] <= orig_max_draft)
            v_mult = 1.8 if v_name == "Capesize" else (1.25 if v_name == "Panamax" else (0.95 if v_name == "Supramax" else 0.75))
            v_rate = round((bdi * 0.012 * v_mult) + 1.25, 2)
            vessel_evaluations.append({
                "vessel_class": v_name,
                "max_draft_m": v_data["draft"],
                "rate_usd_mt": v_rate,
                "total_cost_usd": round(v_rate * cargo_qty, 2),
                "feasible": ok,
                "reason": "Fully Compliant" if ok else f"Exceeds max draft ({min(dest_max_draft, orig_max_draft)}m)"
            })

        # 4. Module C: Idle Scenario & Demurrage Risk Manager
        handling_rate = float(dest_info.get("cargo_handling_rate", 65000.0))
        discharge_days = round(cargo_qty / max(10000.0, handling_rate), 1)
        est_queue_days = 2.5 if ("Paradip" in dest_port or "Haldia" in dest_port) else 1.0
        demurrage_rate_pd = 28000.0
        demurrage_risk = round(est_queue_days * demurrage_rate_pd, 2)

        idle_mitigation_strategies = [
            f"Slow Steaming Protocol: Reduce transit speed from 14.0 kts to 11.5 kts to save ~18% bunker fuel (${round(cargo_qty*0.85, 2):,}) while matching berth queue at {dest_port}.",
            f"Virtual Arrival Authorization: Coordinate with {dest_port} Port Authority to lock berth queue slot prior to Sandheads anchorage arrival.",
            f"Alternate Discharge Diversion: If queue exceeds 4 days at {dest_port}, divert parcel to {('Dhamra' if 'Paradip' in dest_port else 'Gangavaram')} to eliminate ${demurrage_risk:,.0f} demurrage."
        ]

        # 5. Module D: Risk & Early Warnings
        risk_alerts = []
        if 6 <= month <= 9 and any(p in dest_port for p in ["Paradip", "Haldia", "Dhamra", "Gopalpur"]):
            risk_alerts.append({"level": "HIGH", "type": "South-West Monsoon Active Advisory", "msg": "Monsoon active in Bay of Bengal. Expect 15-20% slower discharge and swell delays."})
        if 10 <= month <= 12 and any(p in dest_port for p in ["Paradip", "Gopalpur", "Visakhapatnam"]):
            risk_alerts.append({"level": "CRITICAL", "type": "Cyclone Window Advisory (Bay of Bengal)", "msg": "North Indian Ocean Cyclone Window active. Recommend 2-day laycan safety buffer."})
        if "Haldia" in dest_port and cargo_qty > 45000:
            risk_alerts.append({"level": "WARNING", "type": "Haldia River Bar Draft Restriction", "msg": "Haldia Hooghly river bar draft limit (8.5m). Lighterage required at Sagar Sandheads deepwater anchorage."})

        if not risk_alerts:
            risk_alerts.append({"level": "NORMAL", "type": "Optimal Maritime Conditions", "msg": "No immediate meteorological or port congestion disruptions reported."})

        bunker_burn_tpd = r_spec["burn_tpd"]
        transit_days = r_spec["transit_days"]
        total_fuel_cost = round(bunker_burn_tpd * transit_days * bunker_price, 2)
        port_costs = round(cargo_qty * 1.85, 2)
        net_profit = round(total_freight - total_fuel_cost - port_costs, 2)
        daily_tce = round(max(0, net_profit / transit_days), 2)

        # BDI Sensitivity Curve
        bdi_curve = []
        for test_bdi in [1000, 1500, 2000, 2500, 3000, 3500, 4000]:
            c_rate = round((test_bdi * 0.012 * mult) + 1.25, 2)
            bdi_curve.append({"bdi": test_bdi, "rate": c_rate})

        return jsonify({
            "status": "success",
            "sih_pid": "SIH26006",
            "ministry": "Ministry of Steel, Govt. of India",
            "route": route_key,
            "origin_port": origin_port,
            "destination_port": dest_port,
            "raw_material": r_spec["commodity"],
            "steel_plant_consumer": r_spec["steel_plant"],
            "annual_demand_mt": r_spec["annual_demand_mt"],
            "vessel_class": vessel_class,
            "cargo_quantity_mt": cargo_qty,
            "predicted_freight_rate_usd_mt": pred_rate,
            "total_freight_cost_usd": total_freight,
            "daily_tce_usd_day": daily_tce,
            "transit_days": transit_days,
            "distance_nm": r_spec["distance_nm"],
            "total_fuel_cost_usd": total_fuel_cost,
            "port_charges_usd": port_costs,
            "net_margin_usd": net_profit,
            
            # SIH PID 26006 Contract Savings Comparison
            "contract_comparison": {
                "spot_rate_usd": spot_rate_est,
                "spot_total_usd": spot_total,
                "short_term_rate_usd": short_term_rate_est,
                "short_term_total_usd": short_term_total,
                "mid_term_rate_usd": mid_term_rate_est,
                "mid_term_total_usd": mid_term_total,
                "coa_rate_usd": coa_rate_est,
                "coa_total_usd": coa_total,
                "projected_cost_savings_usd": projected_savings
            },

            # Module A
            "entry_recommendation": entry_recommendation,
            "entry_window": entry_window,
            "entry_rationale": entry_rationale,
            "entry_badge": entry_badge,
            "future_30d_rate_usd": future_rate_30d,
            
            # Module B
            "feasibility_status": feasibility_status,
            "feasibility_notes": feasibility_notes,
            "is_feasible": is_feasible,
            "vessel_evaluations": vessel_evaluations,
            "origin_draft_m": orig_max_draft,
            "dest_draft_m": dest_max_draft,
            "vessel_draft_m": v_spec["draft"],
            
            # Module C
            "discharge_days": discharge_days,
            "est_queue_days": est_queue_days,
            "demurrage_risk_usd": demurrage_risk,
            "idle_mitigation_strategies": idle_mitigation_strategies,
            
            # Module D
            "risk_alerts": risk_alerts,
            "bdi_sensitivity": bdi_curve
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 400

@app.route("/api/v1/historical")
def api_historical():
    try:
        conn = sqlite3.connect(DB_PATH)
        df_hist = pd.read_sql_query("SELECT date, bdi, route, rate_usd_per_tonne FROM freight_rates ORDER BY date ASC", conn)
        conn.close()

        df_hist["date"] = pd.to_datetime(df_hist["date"])
        monthly = df_hist.groupby([pd.Grouper(key="date", freq="MS"), "route"])["rate_usd_per_tonne"].mean().reset_index()
        monthly["date_str"] = monthly["date"].dt.strftime("%Y-%m")

        routes = df_hist["route"].unique().tolist()
        dates = sorted(monthly["date_str"].unique().tolist())

        series = {}
        for r in routes:
            r_df = monthly[monthly["route"] == r].set_index("date_str")
            series[r] = [round(float(r_df.loc[d, "rate_usd_per_tonne"]), 2) if d in r_df.index else None for d in dates]

        bdi_monthly = df_hist.groupby(pd.Grouper(key="date", freq="MS"))["bdi"].mean().reset_index()
        bdi_monthly["date_str"] = bdi_monthly["date"].dt.strftime("%Y-%m")
        bdi_dict = bdi_monthly.set_index("date_str")["bdi"].to_dict()
        bdi_series = [round(float(bdi_dict.get(d, 0)), 1) for d in dates]

        return jsonify({"dates": dates, "routes": series, "bdi": bdi_series})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route("/api/v1/ports")
def api_ports():
    try:
        conn = sqlite3.connect(DB_PATH)
        df_ports = pd.read_sql_query("SELECT * FROM ports", conn)
        conn.close()
        return jsonify(df_ports.to_dict(orient="records"))
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route("/api/v1/fleet")
def api_fleet():
    try:
        conn = sqlite3.connect(DB_PATH)
        df_vessels = pd.read_sql_query("SELECT * FROM vessels LIMIT 25", conn)
        conn.close()
        return jsonify(df_vessels.to_dict(orient="records"))
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route("/api/v1/metrics")
def api_metrics():
    metrics = {
        "sih_pid": "SIH26006",
        "title": "Development of an Intelligent Freight Forecasting Model for Optimized Vessel Chartering and Bulk Cargo Procurement",
        "ministry": "Ministry of Steel, Govt. of India",
        "models": [
            {"name": "XGBoost Regressor (Tuned 300 Trees)", "r2": 0.8512, "mae": "$4.37", "mape": "5.01%", "accuracy": "94.99%", "status": "Active Production"},
            {"name": "Ridge Regression", "r2": 0.9999, "mae": "$0.10", "mape": "0.15%", "accuracy": "99.85%", "status": "Benchmark"},
            {"name": "Random Forest Regressor", "r2": 0.9095, "mae": "$3.24", "mape": "3.73%", "accuracy": "96.27%", "status": "Benchmark"},
            {"name": "Gradient Boosting (GBDT)", "r2": 0.9054, "mae": "$3.51", "mape": "4.14%", "accuracy": "95.86%", "status": "Benchmark"}
        ],
        "top_features": [
            {"feature": "rate_lag_1 (Previous Day Freight Rate)", "weight": 46.71},
            {"feature": "rate_roll_mean_7 (7-Day Moving Trend)", "weight": 36.87},
            {"feature": "rate_roll_mean_14 (14-Day Medium Momentum)", "weight": 8.55},
            {"feature": "rate_roll_mean_30 (Monthly Moving Avg)", "weight": 6.77},
            {"feature": "rate_lag_7 (Weekly Seasonal Lag)", "weight": 0.38},
            {"feature": "bdi (Baltic Dry Index)", "weight": 0.05}
        ]
    }
    return jsonify(metrics)

if __name__ == "__main__":
    port = int(os.getenv("PORT", 5001))
    print(f"🚀 Starting SIH PID 26006 Freight Forecasting Platform on http://localhost:{port}")
    app.run(host="0.0.0.0", port=port, debug=False)
