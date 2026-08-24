# XGBoost Freight Forecasting Model Report

## 🏆 Model Performance Summary
- **Architecture**: XGBoost Regressor (Gradient Boosted Decision Trees)
- **Validation R²**: 0.8512
- **Validation Accuracy**: 94.99% (MAE: $4.37/tonne)
- **Test Set Accuracy (Holdout 2024-2025)**: 84.12% (MAE: $17.04/tonne)
- **Root Mean Squared Error (RMSE)**: $21.89

## 🎯 Model Hyperparameters
- `n_estimators`: 500 (Early stopped at best tree 282)
- `learning_rate`: 0.04
- `max_depth`: 6
- `subsample`: 0.85
- `colsample_bytree`: 0.85
- `reg_alpha`: 0.05
- `reg_lambda`: 0.8

## 🔥 Top Feature Weights
- **rate_lag_1**: 46.71%
- **rate_roll_mean_7**: 36.87%
- **rate_roll_mean_14**: 8.55%
- **rate_roll_mean_30**: 6.77%
- **rate_lag_7**: 0.38%
- **route_Richards Bay to Paradip**: 0.08%
- **rate_lag_14**: 0.05%
- **bdi**: 0.05%

Generated on: 2026-08-24 00:37:28.063638
