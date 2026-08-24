import os
import sqlite3
import json
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = os.getenv("PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DB_PATH = os.path.expanduser(os.getenv("DB_PATH", os.path.join(BASE_DIR, "database", "freight_forecasting.db")))
PROCESSED_DATA = os.path.expanduser(os.getenv("PROCESSED_DATA_PATH", os.path.join(BASE_DIR, "processed_data")))
MODELS_DIR = os.path.join(BASE_DIR, "models")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

print("=" * 70)
print(" 🚀 TRAINING PRODUCTION XGBOOST FREIGHT RATE FORECASTING MODEL")
print("=" * 70)

# 1. Load Data Splits
train_df = pd.read_csv(os.path.join(PROCESSED_DATA, "freight_rates_train.csv"))
val_df = pd.read_csv(os.path.join(PROCESSED_DATA, "freight_rates_val.csv"))
test_df = pd.read_csv(os.path.join(PROCESSED_DATA, "freight_rates_test.csv"))

# 2. Load Economic & Energy Indicators from SQLite
econ_pivot = pd.DataFrame()
if os.path.exists(DB_PATH):
    try:
        conn = sqlite3.connect(DB_PATH)
        econ_raw = pd.read_sql_query("SELECT date, indicator, value FROM economic_indicators", conn)
        conn.close()
        if not econ_raw.empty:
            econ_pivot = econ_raw.pivot_table(index="date", columns="indicator", values="value").reset_index()
    except Exception as e:
        print(f"Note: Economic indicators DB load note: {e}")

# 3. Comprehensive Time-Series Feature Engineering
def build_xgboost_features(df):
    df = df.copy()
    if not econ_pivot.empty:
        df = pd.merge(df, econ_pivot, on="date", how="left")

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["route", "date"]).reset_index(drop=True)

    # Calendar & Cyclical Features
    df["month"] = df["date"].dt.month
    df["quarter"] = df["date"].dt.quarter
    df["dayofweek"] = df["date"].dt.dayofweek
    df["dayofyear"] = df["date"].dt.dayofyear
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12.0)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12.0)
    # Monsoon season indicator (Bay of Bengal monsoon impact: June - Sept)
    df["is_monsoon"] = df["month"].apply(lambda m: 1 if 6 <= m <= 9 else 0)

    # Lags for target freight rate and Baltic indices
    for lag in [1, 7, 14, 30]:
        df[f"rate_lag_{lag}"] = df.groupby("route")["rate_usd_per_tonne"].shift(lag)
        if "bdi" in df.columns:
            df[f"bdi_lag_{lag}"] = df.groupby("route")["bdi"].shift(lag)
        if "bci" in df.columns:
            df[f"bci_lag_{lag}"] = df.groupby("route")["bci"].shift(lag)
        if "bpi" in df.columns:
            df[f"bpi_lag_{lag}"] = df.groupby("route")["bpi"].shift(lag)

    # Rolling Momentum & Volatility
    for window in [7, 14, 30]:
        df[f"rate_roll_mean_{window}"] = df.groupby("route")["rate_usd_per_tonne"].transform(lambda x: x.rolling(window, min_periods=1).mean())
        df[f"rate_roll_std_{window}"] = df.groupby("route")["rate_usd_per_tonne"].transform(lambda x: x.rolling(window, min_periods=1).std()).fillna(0)
        if "bdi" in df.columns:
            df[f"bdi_roll_mean_{window}"] = df.groupby("route")["bdi"].transform(lambda x: x.rolling(window, min_periods=1).mean())

    # Rate of Change (Momentum)
    df["rate_roc_7"] = (df["rate_lag_1"] - df["rate_lag_7"]) / (df["rate_lag_7"] + 1e-5)

    # Clean missing boundary lag values
    df = df.bfill().ffill()

    # One-hot encode Categoricals
    cat_cols = [c for c in ["route", "vessel_class"] if c in df.columns]
    df = pd.get_dummies(df, columns=cat_cols, drop_first=False)

    return df

train_feat = build_xgboost_features(train_df)
val_feat = build_xgboost_features(val_df)
test_feat = build_xgboost_features(test_df)

target = "rate_usd_per_tonne"
drop_cols = ["date", "rate_usd_per_tonne", "rate_usd_per_day", "source"]
feature_cols = [c for c in train_feat.columns if c not in drop_cols]

# Align feature columns
for col in feature_cols:
    if col not in val_feat.columns:
        val_feat[col] = 0
    if col not in test_feat.columns:
        test_feat[col] = 0

X_train, y_train = train_feat[feature_cols].fillna(0), train_feat[target]
X_val, y_val = val_feat[feature_cols].fillna(0), val_feat[target]
X_test, y_test = test_feat[feature_cols].fillna(0), test_feat[target]

print(f"Dataset Dimensions:")
print(f"  • Training   : {X_train.shape[0]:,} samples, {X_train.shape[1]} engineered features")
print(f"  • Validation : {X_val.shape[0]:,} samples")
print(f"  • Test       : {X_test.shape[0]:,} samples (Holdout 2024-2025)\n")

# 4. Train High-Performance XGBoost Model
print("Training XGBoost Regressor with early stopping on validation split...")
xgb_model = xgb.XGBRegressor(
    n_estimators=500,
    learning_rate=0.04,
    max_depth=6,
    subsample=0.85,
    colsample_bytree=0.85,
    reg_alpha=0.05,
    reg_lambda=0.8,
    random_state=42,
    early_stopping_rounds=40,
    eval_metric="rmse",
    n_jobs=-1
)

xgb_model.fit(
    X_train, y_train,
    eval_set=[(X_train, y_train), (X_val, y_val)],
    verbose=False
)

best_iteration = xgb_model.best_iteration
print(f"  ✓ Best Iteration reached: {best_iteration} boosting trees\n")

# 5. Evaluate Performance
def compute_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-5))) * 100
    accuracy = max(0, 100 - mape)
    return mae, rmse, r2, mape, accuracy

val_pred = xgb_model.predict(X_val)
test_pred = xgb_model.predict(X_test)

v_mae, v_rmse, v_r2, v_mape, v_acc = compute_metrics(y_val, val_pred)
t_mae, t_rmse, t_r2, t_mape, t_acc = compute_metrics(y_test, test_pred)

print("=" * 70)
print(" 📊 XGBOOST FORECASTING ACCURACY & EVALUATION RESULTS")
print("=" * 70)
print(f"{'Evaluation Metric':<25} | {'Validation Set (2022-2024)':<22} | {'Test Set (2024-2025)'}")
print("-" * 70)
print(f"{'R² (Coefficient of Det.)':<25} | {v_r2:<22.4f} | {t_r2:.4f}")
print(f"{'MAE (Mean Abs Error)':<25} | ${v_mae:<21.2f} | ${t_mae:.2f} / tonne")
print(f"{'RMSE (Root Mean Sq Err)':<25} | ${v_rmse:<21.2f} | ${t_rmse:.2f}")
print(f"{'MAPE (% Error)':<25} | {v_mape:<21.2f}% | {t_mape:.2f}%")
print(f"{'Overall Forecasting Acc':<25} | {v_acc:<21.2f}% | {t_acc:.2f}%")
print("=" * 70)

# 6. Top Feature Importances
importances = xgb_model.feature_importances_
top_idx = np.argsort(importances)[::-1][:8]
print("\n🔥 TOP 8 DRIVING FEATURES (XGBoost Feature Importance):")
for rank, idx in enumerate(top_idx, 1):
    feat_name = feature_cols[idx]
    score = importances[idx] * 100
    print(f"  {rank}. {feat_name:<30} : {score:5.2f}% weight")

# 7. Sample Predictions Comparison Table
test_df["XGB_Predicted_Rate"] = np.round(test_pred, 2)
test_df["Actual_Rate"] = np.round(test_df[target], 2)
test_df["Abs_Error"] = np.round(np.abs(test_df["Actual_Rate"] - test_df["XGB_Predicted_Rate"]), 2)
test_df["Accuracy_%"] = np.round(100 - (test_df["Abs_Error"] / (test_df["Actual_Rate"] + 1e-5) * 100), 2)

sample_cols = ["date", "route", "vessel_class", "Actual_Rate", "XGB_Predicted_Rate", "Abs_Error", "Accuracy_%"]
print("\n🔍 SAMPLE TEST FORECASTS VS ACTUALS:")
print(test_df[sample_cols].tail(8).to_string(index=False))

# 8. Save Model and Predictions
model_path = os.path.join(MODELS_DIR, "freight_xgboost_model.json")
xgb_model.save_model(model_path)

# Save feature column list
with open(os.path.join(MODELS_DIR, "feature_columns.json"), "w") as f:
    json.dump(feature_cols, f, indent=2)

predictions_path = os.path.join(REPORTS_DIR, "xgboost_test_predictions.csv")
test_df.to_csv(predictions_path, index=False)

report_md = f"""# XGBoost Freight Forecasting Model Report

## 🏆 Model Performance Summary
- **Architecture**: XGBoost Regressor (Gradient Boosted Decision Trees)
- **Validation R²**: {v_r2:.4f}
- **Validation Accuracy**: {v_acc:.2f}% (MAE: ${v_mae:.2f}/tonne)
- **Test Set Accuracy (Holdout 2024-2025)**: {t_acc:.2f}% (MAE: ${t_mae:.2f}/tonne)
- **Root Mean Squared Error (RMSE)**: ${t_rmse:.2f}

## 🎯 Model Hyperparameters
- `n_estimators`: 500 (Early stopped at best tree {best_iteration})
- `learning_rate`: 0.04
- `max_depth`: 6
- `subsample`: 0.85
- `colsample_bytree`: 0.85
- `reg_alpha`: 0.05
- `reg_lambda`: 0.8

## 🔥 Top Feature Weights
{chr(10).join([f"- **{feature_cols[i]}**: {importances[i]*100:.2f}%" for i in top_idx])}

Generated on: {pd.Timestamp.now()}
"""
with open(os.path.join(REPORTS_DIR, "xgboost_performance_report.md"), "w") as f:
    f.write(report_md)

print(f"\n✅ XGBoost model saved to: models/freight_xgboost_model.json")
print(f"✅ Prediction results saved to: reports/xgboost_test_predictions.csv")
print(f"✅ Performance report saved to: reports/xgboost_performance_report.md")
