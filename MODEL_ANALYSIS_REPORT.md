# Cardiovascular Disease Detection Engine - Detailed End-to-End Report
**Project:** Cardio Risk Prediction System  
**Workspace:** `c:\Users\ADMIN\Documents\Projects\ML`  
**Report Date:** April 20, 2026

## Executive Summary

This project is an end-to-end cardiovascular disease risk prediction system that classifies a patient as either **Low CVD Risk (Class 0)** or **High CVD Risk (Class 1)** from structured clinical and lifestyle inputs.

The system is designed around three layers of intelligence:

1. A **Logistic Regression extractor** that creates a calibrated linear signal from the raw clinical inputs.
2. Two expert learners, **Random Forest** and **Gradient Boosting**, that capture non-linear relationships and interaction effects.
3. An **AutoGluon final decision layer** that consumes engineered meta-features from the three-model architecture and produces the deployed final prediction.

The current production bundle is **`ensemble_model.pkl`**, and the deployed decision object is **`AutoGluonFinalDecision`**. The strongest standalone model in the latest saved metrics is **GradientBoosting**, with **ROC-AUC 0.9770**.

## What the system does

The application accepts these patient variables:

- age_years
- height
- weight
- ap_hi
- ap_lo
- cholesterol
- gluc
- smoke
- alco
- active

From those values, the pipeline computes additional derived clinical signals such as BMI, pulse pressure, mean arterial pressure, hypertension flags, risk factor counts, and a composite risk score. The model then returns:

- predicted class
- predicted label
- risk probability
- confidence margin
- supporting clinical features
- downloadable text and JSON evidence reports

The same trained bundle is used by both the **Streamlit interface** and the **Flask interface**, so the training and prediction paths remain aligned.

## System architecture

### High-level flow

```text
Raw clinical inputs
    -> feature engineering
    -> base model extraction and expert prediction
    -> meta-feature construction
    -> AutoGluon final decision
    -> UI output and report export
```

### Code path overview

- [cardio.py](cardio.py) handles training, evaluation, model serialization, and CLI prediction.
- [ensemble_models.py](ensemble_models.py) holds import-safe custom classes used by the saved pickle artifacts.
- [streamlit_app.py](streamlit_app.py) provides the interactive clinical UI and dashboard.
- [flask_cardio_system.py](flask_cardio_system.py) provides the API and HTML/JS interface.
- [outputs/metrics.csv](outputs/metrics.csv) stores the latest leaderboard metrics.
- [outputs/run_metadata.json](outputs/run_metadata.json) stores the active deployment metadata.

## End-to-end pipeline

### 1. Input collection

The user enters a patient profile through the Streamlit or Flask interface. The forms are limited to clinically relevant values and use validation ranges to avoid invalid prediction requests.

### 2. Feature engineering

The training and inference path both pass through the same feature-building logic in `cardio.py`. This is critical because it ensures the models see the same feature layout during training and production.

The engineered features include:

- BMI = weight / (height in meters)^2
- Pulse pressure = ap_hi - ap_lo
- Mean arterial pressure (MAP)
- Hypertension flag
- Risk factor count
- Composite risk score
- Other compatibility features required by the saved bundles

### 3. Three-model base architecture

The system uses a three-model architecture before the final AutoGluon decision layer:

- Logistic Regression as the extractor
- Random Forest as one expert
- Gradient Boosting as the second expert

### 4. Meta-feature generation

The final layer does not consume the raw inputs alone. It receives meta-features such as:

- Logistic Regression probability
- Logistic Regression logit
- Random Forest probability
- Gradient Boosting probability
- Ensemble probability
- Probability gap between experts
- Probability mean
- Weighted ensemble strength

### 5. Final decision layer

AutoGluon Tabular is used as the last stage to combine the meta-features and make the final classification decision. This gives the system a stacked decision process rather than relying on a single raw model output.

### 6. Reporting and UI

The interfaces show:

- predicted class and label
- risk probability
- confidence margin
- half-circle risk meter
- dashboard charts
- quick clinical analysis
- downloadable TXT and JSON reports

## Why these models were used

### Logistic Regression

**Why it was included:**

- It is fast, stable, and easy to interpret.
- It provides a simple linear signal that works well as a feature extractor.
- It is useful when building stacked systems because it creates a compact probability estimate from the raw clinical space.

**What it contributes:**

- A calibrated base signal
- A logit transformation that helps later stages see a more expressive representation of linear risk
- A strong baseline for comparison

**Strengths:**

- Interpretable
- Fast inference
- Low memory footprint
- Good for stable baseline behavior

**Limitations:**

- Cannot model complex non-linear interactions as effectively as tree ensembles

### Random Forest

**Why it was included:**

- Cardiovascular risk often depends on non-linear thresholds and feature interactions.
- Random Forest handles mixed patterns well and is robust to noisy inputs.
- It is a strong tree-based expert for tabular medical data.

**What it contributes:**

- Non-linear decision support
- Robustness to outliers
- A probability output that complements the linear extractor

**Strengths:**

- Good generalization
- Parallelizable training
- Captures interaction effects

**Limitations:**

- Heavier than logistic regression
- Less interpretable than linear models

### Gradient Boosting

**Why it was included:**

- Boosting is usually very strong on structured tabular data.
- It builds trees sequentially, correcting residual mistakes from earlier stages.
- In this project it became the best standalone model.

**What it contributes:**

- High predictive accuracy
- Strong ROC-AUC performance
- Good discrimination on medically relevant thresholds

**Strengths:**

- Excellent performance on tabular data
- Captures complex feature interactions
- Often outperforms simple baselines

**Limitations:**

- More sensitive to tuning than a baseline linear model
- More complex than Logistic Regression

### AutoGluon final decision layer

**Why it was included:**

- The base ensemble is already informative, but the final decision can be improved by a meta-model that sees all internal signals together.
- AutoGluon was chosen to act as the top-level decision layer because it can learn from the base model outputs and engineered features.
- This gives a stacked architecture that is more flexible than a single hard-coded weighted average.

**What it contributes:**

- Final decision blending
- Meta-learning on ensemble signals
- Better use of model disagreement and confidence patterns

**Important note:**

AutoGluon is not always the best standalone performer on this synthetic dataset. The latest metrics show GradientBoosting as the top single model, but AutoGluon still plays the role of the final integrated decider in the deployment architecture.

## Detailed model architecture

### Three-model base layer

```text
Raw features
   -> Logistic Regression extractor
   -> Random Forest expert
   -> Gradient Boosting expert
   -> weighted ensemble probability
```

### Final stacked decision layer

```text
Raw features + base predictions + engineered meta-features
   -> AutoGluon TabularPredictor
   -> final class probability
   -> final class decision
```

### Saved deployment metadata

From `outputs/run_metadata.json`:

- deployed_model: `AutoGluonFinalDecision`
- deployed_bundle: `ensemble_model.pkl`
- auto_best_model: `GradientBoosting`
- auto_best_auc: `0.977032`
- final decider: `AutoGluonFinalDecision`
- experts: `RandomForest`, `GradientBoosting`
- extractor: `LogisticRegression`
- ensemble weights: rf `0.6`, gb `0.4`

## Current performance summary

Latest metrics from `outputs/metrics.csv`:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| GradientBoosting | 0.9250 | 0.9276 | 0.9220 | 0.9248 | 0.9770 |
| ThreeModelEnsemble | 0.9220 | 0.9220 | 0.9220 | 0.9220 | 0.9759 |
| RandomForest | 0.9230 | 0.9273 | 0.9180 | 0.9226 | 0.9757 |
| AutoGluonFinalDecision | 0.9220 | 0.9105 | 0.9360 | 0.9231 | 0.9725 |
| LogisticRegression | 0.8520 | 0.8548 | 0.8480 | 0.8514 | 0.9208 |

### Interpretation

- **GradientBoosting** is the strongest standalone model in this run.
- **ThreeModelEnsemble** is very close to GradientBoosting and provides a stable combined base signal.
- **RandomForest** performs strongly and complements boosting by capturing a different style of decision boundary.
- **AutoGluonFinalDecision** is used as the top-level decision layer even though it is not the best standalone metric winner. Its role is to learn from the base model signals rather than compete only as a raw classifier.
- **LogisticRegression** is intentionally weaker as a final classifier but valuable as an extractor and calibration source.

## Feature engineering details

The project uses derived features to make the clinical signals more informative:

- **BMI**: derived from height and weight
- **Pulse pressure**: systolic minus diastolic blood pressure
- **MAP**: mean arterial pressure
- **Hypertension flag**: identifies elevated blood pressure patterns
- **Risk factors**: combines smoking, alcohol, cholesterol, glucose, and activity context
- **Risk score**: composite clinical score used in the meta layer

### Why feature engineering matters

Raw clinical data is helpful, but cardiovascular risk is not determined by one value alone. Derived features improve the model’s ability to detect relationships such as:

- elevated BMI with hypertension
- high systolic and diastolic pressure together
- clustering of lifestyle risk factors
- metabolic risk patterns from cholesterol and glucose

## Data and training process

### Dataset behavior

The training script can work with a real dataset if provided, or generate synthetic data when no dataset is available. This allows the pipeline to run end to end in the workspace without blocking on missing input files.

### Training stages

1. Load dataset or create synthetic data
2. Build engineered features
3. Train the base models
4. Train and tune the stacked decision layer
5. Evaluate accuracy, precision, recall, F1, and ROC-AUC
6. Save model bundles and metrics
7. Generate metadata for the deployed architecture

### Serialization artifacts

Main artifacts written by the project:

- `outputs/best_model.pkl`
- `outputs/ensemble_model.pkl`
- `outputs/metrics.csv`
- `outputs/run_metadata.json`
- `outputs/autogluon_predictor/`

The `Model/` directory also preserves multiple historical PKL artifacts for reference and compatibility.

## Interface layer details

### Streamlit UI

The Streamlit app provides:

- clinical input console
- preset high-risk and low-risk examples
- prediction output card
- half-circle risk meter
- downloadable TXT and JSON reports
- analytics dashboard with charts and analysis

### Flask UI

The Flask interface provides:

- a single-file HTML/CSS/JS app
- model selection support
- API-backed prediction
- charts and dashboard panels
- preset loading buttons
- model metrics display

### Why both UIs exist

- Streamlit is better for a compact analyst-facing workflow.
- Flask is better when a custom front-end or API-driven deployment is needed.
- Both interfaces load the same saved model bundles, so predictions stay consistent.

## Decision reporting logic

The output report includes:

- timestamp
- model name
- predicted class and label
- risk probability
- confidence margin
- raw input values
- computed features

### Why this reporting structure is useful

It makes the system auditable. Anyone reviewing a prediction can see:

- what the model predicted
- how confident it was
- what inputs were used
- what engineered features were derived

This is especially important for a medical screening tool where traceability matters.

## Operational notes

- The active production bundle is cached by the UI layer to avoid repeated loading overhead.
- Preset loading is calibrated against the current saved model so the buttons remain consistent with the deployed artifact.
- The app uses the saved `best_model.pkl` bundle for interactive prediction, while the overall architecture still retains the AutoGluon final-decision design in the training artifacts and metadata.

## Strengths of the current system

- End-to-end working pipeline from raw input to prediction
- Multiple model layers rather than one flat classifier
- Clinically relevant feature engineering
- Stable UI with charts and downloadable evidence
- Shared model bundle between Flask and Streamlit
- Import-safe custom model classes for reliable loading

## Limitations and caveats

- The data in this workspace is synthetic or limited, so the metrics should not be treated as clinical validation.
- AutoGluon does not always outperform the best standalone boosted tree model on this dataset.
- The current system is a prediction and screening prototype, not a diagnostic device.
- Real deployment would require external validation, calibration analysis, bias review, and medical oversight.

## Conclusion

This project is a complete cardiovascular risk prediction system with a layered machine learning architecture:

- Logistic Regression for fast extraction and calibration
- Random Forest and Gradient Boosting as the main expert learners
- AutoGluon as the final stacked decision layer

The current metrics show that GradientBoosting is the best standalone model, but the deployment keeps the richer multi-model design so the system can use both ensemble diversity and meta-learning. The app now provides a usable interface, charts, quick analysis, exportable reports, and a reproducible model bundle for both browser-based and API-based workflows.

## Related files

- [cardio.py](cardio.py)
- [ensemble_models.py](ensemble_models.py)
- [streamlit_app.py](streamlit_app.py)
- [flask_cardio_system.py](flask_cardio_system.py)
- [outputs/metrics.csv](outputs/metrics.csv)
- [outputs/run_metadata.json](outputs/run_metadata.json)
