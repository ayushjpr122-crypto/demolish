import os
import sqlite3
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = os.getenv("PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DB_PATH = os.path.expanduser(os.getenv("DB_PATH", os.path.join(BASE_DIR, "database", "freight_forecasting.db")))
PROCESSED_DATA = os.path.expanduser(os.getenv("PROCESSED_DATA_PATH", os.path.join(BASE_DIR, "processed_data")))
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
os.makedirs(REPORTS_DIR, exist_ok=True)

print("🚢 Step: Training Freight Rate Forecasting Baseline Model...")

# 1. Load train, val, test datasets
train_df = pd.read_csv(os.path.join(PROCESSED_DATA, "freight_rates_train.csv"))
val_df = pd.read_csv(os.path.join(PROCESSED_DATA, "freight_rates_val.csv"))
test_df = pd.read_csv(os.path.join(PROCESSED_DATA, "freight_rates_test.csv"))

# 2. Load economic context from database
conn = sqlite3.connect(DB_PATH)
econ_df = pd.read_sql_query("SELECT date, indicator, value FROM economic_indicators", conn)
conn.close()

econ_pivot = econ_df.pivot_table(index="date", columns="indicator", values="value").reset_index()

def prepare_features(df):
    # Merge economic indicators
    merged = pd.merge(df, econ_pivot, on="date", how="left")
    merged["date"] = pd.to_datetime(merged["date"])
    merged = merged.sort_values(["route", "date"])

    # Feature engineering: date features
    merged["month"] = merged["date"].dt.month
    merged["quarter"] = merged["date"].dt.quarter
    merged["dayofweek"] = merged["date"].dt.dayofweek

    # Lag features per route
    for lag in [1, 7, 14, 30]:
        merged[f"rate_lag_{lag}"] = merged.groupby("route")["rate_usd_per_tonne"].shift(lag)
        merged[f"bdi_lag_{lag}"] = merged.groupby("route")["bdi"].shift(lag)

    # Rolling statistics
    merged["rate_rolling_7_mean"] = merged.groupby("route")["rate_usd_per_tonne"].transform(lambda x: x.rolling(7, min_periods=1).mean())
    merged["rate_rolling_30_mean"] = merged.groupby("route")["rate_usd_per_tonne"].transform(lambda x: x.rolling(30, min_periods=1).mean())

    # Fill NaNs from initial lag steps
    merged = merged.bfill().ffill()

    # One-hot encoding
    cat_cols = ["route", "vessel_class"]
    merged = pd.get_dummies(merged, columns=cat_cols, drop_first=True)

    return merged

train_feat = prepare_features(train_df)
val_feat = prepare_features(val_df)
test_feat = prepare_features(test_df)

# Align columns across splits
feature_cols = [c for c in train_feat.columns if c not in [
    "date", "rate_usd_per_tonne", "rate_usd_per_day", "source"
]]

# Ensure all splits have identical feature columns
for col in feature_cols:
    if col not in val_feat.columns:
        val_feat[col] = 0
    if col not in test_feat.columns:
        test_feat[col] = 0

X_train = train_feat[feature_cols].fillna(0)
y_train = train_feat["rate_usd_per_tonne"]

X_val = val_feat[feature_cols].fillna(0)
y_val = val_feat["rate_usd_per_tonne"]

X_test = test_feat[feature_cols].fillna(0)
y_test = test_feat["rate_usd_per_tonne"]

# 3. Train Gradient Boosting Model
model = GradientBoostingRegressor(n_estimators=100, learning_rate=0.08, max_depth=5, random_state=42)
model.fit(X_train, y_train)

# 4. Evaluate
val_preds = model.predict(X_val)
test_preds = model.predict(X_test)

val_mae = mean_absolute_error(y_val, val_preds)
val_rmse = np.sqrt(mean_squared_error(y_val, val_preds))
val_r2 = r2_score(y_val, val_preds)
val_mape = np.mean(np.abs((y_val - val_preds) / y_val)) * 100

test_mae = mean_absolute_error(y_test, test_preds)
test_rmse = np.sqrt(mean_squared_error(y_test, test_preds))
test_r2 = r2_score(y_test, test_preds)
test_mape = np.mean(np.abs((y_test - test_preds) / y_test)) * 100

print("\n" + "="*50)
print("📈 BASELINE MODEL EVALUATION RESULTS (USD/Tonne)")
print("="*50)
print(f"Validation Set  -> MAE: ${val_mae:.2f} | RMSE: ${val_rmse:.2f} | R²: {val_r2:.4f} | MAPE: {val_mape:.2f}%")
print(f"Test Set (Holdout)-> MAE: ${test_mae:.2f} | RMSE: ${test_rmse:.2f} | R²: {test_r2:.4f} | MAPE: {test_mape:.2f}%")
print("="*50)

# Save predictions and metrics report
test_results = test_df.copy()
test_results["predicted_rate_usd_per_tonne"] = test_preds
test_results["prediction_error"] = test_results["rate_usd_per_tonne"] - test_results["predicted_rate_usd_per_tonne"]
test_results.to_csv(os.path.join(REPORTS_DIR, "test_predictions.csv"), index=False)

report_text = f"""# Baseline Freight Forecasting Model Report

## Performance Summary
- **Validation R²**: {val_r2:.4f}
- **Validation MAE**: ${val_mae:.2f} / tonne
- **Validation RMSE**: ${val_rmse:.2f}
- **Validation MAPE**: {val_mape:.2f}%

- **Test R²**: {test_r2:.4f}
- **Test MAE**: ${test_mae:.2f} / tonne
- **Test RMSE**: ${test_rmse:.2f}
- **Test MAPE**: {test_mape:.2f}%

## Features Used
{', '.join(feature_cols[:15])}... ({len(feature_cols)} total features)

Generated on: {pd.Timestamp.now()}
"""
with open(os.path.join(REPORTS_DIR, "model_performance_report.md"), "w") as f:
    f.write(report_text)

print(f"✅ Baseline model training complete! Predictions saved to reports/test_predictions.csv")
