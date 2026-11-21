# Feature Notes — Clinical Health Risk Prediction

## Why Derived Clinical Features Matter
In patient risk modeling, raw measurements alone don't always show how different systems interact. For instance, a normal-looking reading in isolation can mean something very different when paired with age, weight, or blood pressure dynamics. In `src/health_risk_pipeline.py`, we create a small set of interpretable physiological ratios and interaction terms on top of the baseline variables.

## Baseline Telemetry Inputs
These core variables represent patient demographics, vitals, and metabolic markers in the dataset:
- `age` — Patient age in years.
- `bmi` — Body Mass Index (`kg/m²`).
- `systolic_bp` and `diastolic_bp` — Arterial blood pressure readings (`mmHg`).
- `fasting_glucose` — Fasting blood glucose level (`mg/dL`).
- `hba1c` — Glycated hemoglobin (`%`), reflecting longer-term average blood sugar.
- `cholesterol_total` — Total cholesterol (`mg/dL`).
- `resting_hr` — Resting heart rate (`bpm`).

## Engineered Domain Features
Each engineered feature is designed around a clear physiological relationship:

- **`pulse_pressure` (`systolic_bp - diastolic_bp`)**
  Captures the pressure swing between systole and diastole, which often reflects arterial stiffness alongside mean pressure.

- **`map_pressure` (`diastolic_bp + pulse_pressure / 3.0`)**
  Approximates Mean Arterial Pressure (MAP), giving a single summary of average perfusion pressure across the cardiac cycle.

- **`metabolic_index` (`(bmi * fasting_glucose) / 100.0`)**
  Combines body mass and fasting glucose on a convenient scale to highlight joint weight-glycemic load.

- **`cardio_strain_index` (`(systolic_bp * resting_hr) / 1000.0`)**
  Pairs systolic pressure with resting heart rate as a compact indicator of cardiovascular workload.

- **`age_x_hba1c` (`age * hba1c`)**
  Captures cumulative metabolic exposure as patient age and long-term glucose markers rise together.

## Practical Observations
- Keep derived features easy to explain in plain clinical language so SHAP importance charts stay intuitive for non-technical readers.
- Avoid creating dozens of redundant ratios that add noise without improving cross-validation stability.