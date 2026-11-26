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

# Experiments Log

## Overview
This page tracks model iterations, 5-fold cross-validation metrics, feature ablation results, and out-of-fold (OOF) threshold tuning findings for **Clinical Health Risk Prediction**.

---

## 1. Baseline 5-Fold CV Metrics (`LightGBM + XGBoost` Blend)
* **5-Fold ROC-AUC:** `0.7861`
* **OOF LogLoss:** `0.0954`
* **OOF F1 (@0.50):** `0.0278`
* **OOF Accuracy (@0.50):** `0.9800`

---

## 2. Feature Ablation Study (`src/ablation_and_threshold.py`)
| Experiment | Dropped Feature | ROC-AUC | LogLoss | Delta ROC-AUC | Delta LogLoss |
| :--- | :--- | :---: | :---: | :---: | :---: |
| ALL_FEATURES (Baseline) | None | 0.7861 | 0.0954 | +0.0000 | +0.0000 |
| DROP_pulse_pressure | pulse_pressure | 0.7791 | 0.0961 | -0.0069 | +0.0008 |
| DROP_map_pressure | map_pressure | 0.7887 | 0.0951 | +0.0026 | -0.0003 |
| DROP_metabolic_index | metabolic_index | 0.7911 | 0.0955 | +0.0050 | +0.0002 |
| DROP_cardio_strain_index | cardio_strain_index | 0.7829 | 0.0966 | -0.0032 | +0.0012 |
| DROP_age_x_hba1c | age_x_hba1c | 0.7876 | 0.0952 | +0.0015 | -0.0002 |

---

## 3. Threshold Tuning & Class Imbalance Findings
* **Dataset Positives (`high_risk_flag = 1`):** `68` out of `3500` (`1.94%`)
* **Best F1 Threshold (`0.10–0.90` grid):** `0.10` → `F1 = 0.1705`, `Precision = 0.1803`, `Recall = 0.
## 4. Low-Threshold Sweep (`0.005–0.50`)
* **Best F1 Threshold:** `{'threshold': 0.0437, 'f1': 0.2412, 'precision': 0.1832, 'recall': 0.3529, 'accuracy': 0.9569}`
* **Screening Threshold (`Recall >= 0.85`):** `None`

## 5. Feature Selection, Class Weighting & Probability Calibration (5-Fold OOF)
* **Baseline (14 Features, Unweighted):** `ROC-AUC = 0.8092`, `PR-AUC = 0.1247`, `LogLoss = 0.0851`, `Best F1 = 0.2625` (`th = 0.1063`, `Prec = 0.2283`, `Rec = 0.3088`)
* **Feature-Selected (11 Features, Unweighted):** `ROC-AUC = 0.8043`, `PR-AUC = 0.1069`, `LogLoss = 0.0864`, `Best F1 = 0.2346` (`th = 0.0884`) — dropping noisy/engineered columns slightly reduced ranking on this split, showing all 14 features remain strong.
* **14 Features + `scale_pos_weight` (Uncalibrated):** `ROC-AUC = 0.7902`, `PR-AUC = 0.1094`, `LogLoss = 0.1077`, `Brier = 0.0255`, `Best F1 = 0.2069` (`th = 0.2215`)
* **14 Features + `scale_pos_weight` + Sigmoid Calibration:** `ROC-AUC = 0.7543`, `PR-AUC = 0.0779`, `LogLoss = 0.0869`, `Brier = 0.0186`, `Screening Recall >= 0.85`: `Recall = 0.8824` at `th = 0.01` (`Prec = 0.0297`) — improves probability calibration (`LogLoss` / `Brier`) at the cost of lower ranking metrics under a smaller calibration split.
