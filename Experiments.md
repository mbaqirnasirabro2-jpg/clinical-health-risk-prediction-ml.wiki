# Experiments & Validation Log

## How Runs Are Evaluated
Every run in this repository uses **5-fold Stratified K-Fold cross-validation** (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`) so each fold keeps roughly the same proportion of elevated-risk cases (`high_risk_flag`).

We track four complementary metrics on out-of-fold (OOF) predictions:
- **ROC-AUC**: Measures how well predicted probabilities rank higher-risk patients above lower-risk ones across all thresholds.
- **LogLoss**: Checks probability quality and confidence—penalizing overconfident wrong predictions.
- **F1-Score**: Balances precision and recall at the classification threshold (`0.50` in the current baseline).
- **Accuracy**: Overall share of correct binary classifications at the chosen threshold.

## Model Setup Summary
- **LightGBM (`LGBMClassifier`)**: Trained per fold with early stopping (`40` rounds) to limit overfitting on synthetic telemetry.
- **XGBoost (`XGBClassifier`)**: Trained per fold with `logloss` evaluation and early stopping (`40` rounds) for model diversity.
- **Ensemble Blend**: Equal blend (`0.5 * oof_lgb + 0.5 * oof_xgb`) saved to `data/health_risk_oof_predictions.csv`.

## Experiment Log Template
Use the table below to record each iteration as you tune features, thresholds, or models:

| Run / Version | Key Change | 5-Fold ROC-AUC | OOF LogLoss | OOF F1 (@0.50) | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **v1.0 (Baseline)** | 5 engineered features + 5-fold LightGBM & XGBoost equal blend | *Record run output* | *Record run output* | *Record run output* | Generated `visuals/` and `data/` OOF audit |
| **v1.1 (Planned)** | Threshold tuning on OOF probabilities + calibration check | *TBD* | *TBD* | *TBD* | Compare F1/recall trade-off before changing features |

## Next Ideas Worth Testing
1. **Threshold Optimization**: Sweep decision thresholds on out-of-fold probabilities when screening recall matters more than a fixed `0.50` cutoff.
2. **Feature Ablation**: Check whether removing any of the 5 interaction/ratio features improves or hurts cross-validation LogLoss.
3. **Probability Calibration**: Compare raw blended probabilities against calibrated probabilities if deploying decision cutoffs.