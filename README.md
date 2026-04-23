# Cardio Risk Intelligence System

![Python](https://img.shields.io/badge/Python-3.10+-1f6feb?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML%20Core-f7931e?style=for-the-badge&logo=scikitlearn&logoColor=white)
![AutoGluon](https://img.shields.io/badge/AutoGluon-Stacked%20Final%20Decider-0b7285?style=for-the-badge)
![Flask](https://img.shields.io/badge/Flask-API-black?style=for-the-badge&logo=flask&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Interactive%20UI-ff4b4b?style=for-the-badge&logo=streamlit&logoColor=white)

An end-to-end machine learning system for cardiovascular disease risk prediction using structured clinical and lifestyle inputs. The project combines a multi-stage ensemble architecture with deployable interfaces (CLI, Flask API, and Streamlit dashboard) and reproducible artifacts for practical ML operations.

## Why this repository stands out

- Uses a stacked architecture instead of a single-model shortcut.
- Maintains one deployable model bundle across training, API, and UI.
- Includes both analyst-friendly and operator-friendly interfaces.
- Logs metrics and run metadata for reproducibility.
- Demonstrates real-world MLOps patterns in a compact project.

## Performance highlights

Based on the latest run artifacts:

- Best standalone ROC-AUC: `0.9770` (GradientBoosting)
- Deployed decision layer: `AutoGluonFinalDecision`
- Binary prediction output with calibrated probability and confidence margin
- Feature-enriched pipeline with engineered clinical signals

## Dataset

This project is built around the Cardivascular (Cardiovascular) Disease Dataset from Kaggle:

- Dataset: Cardiovascular Disease Dataset
- Source: https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset
- Original delimiter in source CSV: `;`

The training script can generate a synthetic fallback dataset when a source file is not provided or not found, allowing the pipeline to run end-to-end in any environment.

## Architecture

### Model stack

1. Logistic Regression as a calibrated linear extractor
2. Random Forest and Gradient Boosting as non-linear experts
3. AutoGluon Tabular predictor as final meta-decider

### Inference flow

```text
Structured clinical profile
  -> feature engineering (BMI, MAP, pulse pressure, risk factors, risk score)
  -> base model signals (LR / RF / GB)
  -> meta-feature construction
  -> AutoGluon final decision
  -> class label + risk probability + confidence margin
```

### Engineered clinical features

- `BMI`
- `is_hypertensive`
- `pulse_pressure`
- `MAP`
- `high_cholesterol`
- `high_glucose`
- `risk_factors`
- `risk_score`

## Current benchmark table

From `outputs/metrics.csv`:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| GradientBoosting | 0.9250 | 0.9276 | 0.9220 | 0.9248 | 0.9770 |
| ThreeModelEnsemble | 0.9220 | 0.9220 | 0.9220 | 0.9220 | 0.9759 |
| RandomForest | 0.9230 | 0.9273 | 0.9180 | 0.9226 | 0.9757 |
| AutoGluonFinalDecision | 0.9230 | 0.9155 | 0.9320 | 0.9237 | 0.9737 |
| LogisticRegression | 0.8520 | 0.8548 | 0.8480 | 0.8514 | 0.9208 |

Deployment metadata (`outputs/run_metadata.json`) indicates:

- Deployed model: `AutoGluonFinalDecision`
- Deployed bundle: `ensemble_model.pkl`

## Capability matrix

| Capability | Supported |
|---|---|
| End-to-end training pipeline | Yes |
| Model leaderboard export | Yes |
| Unified prediction bundle | Yes |
| CLI single-case prediction | Yes |
| REST API prediction | Yes |
| REST API retraining trigger | Yes |
| Streamlit decision dashboard | Yes |
| Flask web decision console | Yes |

## Project structure

```text
.
├── cardio.py                    # Training + CLI inference entry point
├── ensemble_models.py           # Import-safe model class definitions
├── streamlit_app.py             # Streamlit decision dashboard
├── flask_cardio_system.py       # Flask API + web interface
├── cardio_train.csv             # Dataset file
├── MODEL_ANALYSIS_REPORT.md     # Detailed technical report
├── Model/                       # Exported production bundles + metadata
└── outputs/                     # Metrics, metadata, logs, predictor artifacts
```

## Quickstart (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install pandas numpy scikit-learn autogluon.tabular streamlit flask joblib plotly
```

## Train

```powershell
python cardio.py train --data cardio_train.csv --sep ";" --output-dir outputs
```

Training outputs:

- `outputs/best_model.pkl`
- `outputs/ensemble_model.pkl`
- `outputs/metrics.csv`
- `outputs/run_metadata.json`
- `outputs/autogluon_predictor/`
- mirrored bundles in `Model/`

## CLI prediction

```powershell
python cardio.py predict --model-path outputs/best_model.pkl --age-years 54 --height 168 --weight 79 --ap-hi 145 --ap-lo 92 --cholesterol 2 --gluc 1 --smoke 0 --alco 0 --active 1
```

CLI returns:

- Predicted class
- Human-readable risk label
- Risk probability
- Confidence margin

## Streamlit dashboard

```powershell
streamlit run streamlit_app.py
```

Includes:

- Structured clinical input workflow
- Risk meter and confidence display
- Model telemetry and chart panels
- Downloadable TXT/JSON reporting

## Flask API and web console

```powershell
python flask_cardio_system.py
```

Local base URL:

- `http://127.0.0.1:5000`

### API endpoints

- `POST /api/predict` for risk inference
- `POST /api/train` for model retraining

### Example `POST /api/predict`

```powershell
$payload = @{
  age_years   = 54
  height      = 168
  weight      = 79
  ap_hi       = 145
  ap_lo       = 92
  cholesterol = 2
  gluc        = 1
  smoke       = 0
  alco        = 0
  active      = 1
} | ConvertTo-Json

Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:5000/api/predict" -ContentType "application/json" -Body $payload
```

Response shape:

```json
{
  "predicted_class": 1,
  "predicted_label": "High CVD risk",
  "risk_probability": 0.8123,
  "confidence_margin": 0.3123,
  "model_name": "AutoGluonFinalDecision",
  "model_file": "best_model.pkl"
}
```

## Reproducibility

- `outputs/metrics.csv` tracks evaluation metrics.
- `outputs/run_metadata.json` tracks deployment metadata.
- `Model/` and `outputs/` keep synchronized serialized bundles.

## Special thanks

Special thanks to **Svetlana Ulianova** and the Kaggle community for publishing and maintaining the Cardiovascular Disease Dataset used by this project:

- https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset

This contribution enables practical experimentation, benchmarking, and reproducible cardiovascular ML research.

## Disclaimer

This project is for education and research. It is not a medical device and must not be used as a substitute for professional clinical judgment, diagnosis, or treatment.
