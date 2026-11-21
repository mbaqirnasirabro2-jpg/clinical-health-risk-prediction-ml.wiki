# Clinical Health Risk Prediction — Project Wiki

## About This Project
This project looks at how machine learning and feature engineering can help identify patients who may face higher cardio-metabolic health risk based on routine clinical and physiological measurements. Instead of relying only on raw numbers, the workflow builds meaningful clinical ratios and interaction terms, trains multiple tree-based models using cross-validation, and uses SHAP to see which factors actually drive predictions.

The goal is simple: keep the pipeline structured, transparent, and easy to inspect from data generation all the way to visual diagnostics.

---

## Repository Layout
- `src/health_risk_pipeline.py` — Runs the full workflow: generates patient telemetry, creates derived clinical features, trains models across 5 folds, saves out-of-fold predictions, and produces diagnostic charts.
- `data/clinical_patient_telemetry.csv` — Patient-level clinical and physiological records (`patient_id`, `age`, `bmi`, `systolic_bp`, `diastolic_bp`, `fasting_glucose`, `hba1c`, `cholesterol_total`, `resting_hr`, engineered features, and `high_risk_flag`).
- `data/health_risk_oof_predictions.csv` — Out-of-fold ensemble risk probabilities alongside actual risk labels for each patient.
- `visuals/` — Saved PNG charts used for quick inspection and `README.md` presentation:
  - `risk_probability_distribution.png`
  - `risk_vs_age.png`
  - `shap_health_drivers.png`

---

## How the Data & Features Are Prepared
Raw vitals and lab markers tell part of the story, while combinations of those readings often capture strain or metabolic balance more clearly. In `src/health_risk_pipeline.py`, several domain features are derived alongside the core inputs:

- **Pulse Pressure (`pulse_pressure`)**: Difference between systolic and diastolic blood pressure (`systolic_bp - diastolic_bp`).
- **Mean Arterial Pressure (`map_pressure`)**: Estimated average arterial pressure (`diastolic_bp + pulse_pressure / 3`).
- **Metabolic Index (`metabolic_index`)**: Combined view of body mass and fasting glucose (`(bmi * fasting_glucose) / 100`).
- **Cardio Strain Index (`cardio_strain_index`)**: Interaction between systolic blood pressure and resting heart rate (`(systolic_bp * resting_hr) / 1000`).
- **Age × HbA1c (`age_x_hba1c`)**: Captures long-term glycemic exposure as age increases.

---

## Modeling & Validation Approach
To avoid over-optimistic evaluation on a single train/test split, the pipeline uses **5-fold Stratified K-Fold cross-validation**, preserving class balance across every fold:

1. **LightGBM Classifier** trained with early stopping on validation folds.
2. **XGBoost Classifier** trained alongside it with early stopping (`logloss`).
3. **Ensemble Blend**: Out-of-fold probabilities from both models are combined (`0.5 * LightGBM + 0.5 * XGBoost`) and evaluated using **ROC-AUC**, **LogLoss**, **F1-score**, and **Accuracy**.

---

## Explainability & Visual Diagnostics
A risk score is much more useful when you can see what shapes it. The script collects out-of-fold SHAP explanations from LightGBM and generates three charts in `visuals/`:

1. **Risk Probability Distribution (`risk_probability_distribution.png`)** — Shows how predicted probabilities separate lower-risk and elevated-risk groups.
2. **Predicted Risk Across Patient Age (`risk_vs_age.png`)** — Plots predicted risk scores across ages colored by actual risk status.
3. **SHAP Global Feature Importance (`shap_health_drivers.png`)** — Highlights which clinical and engineered features carry the strongest average impact.

