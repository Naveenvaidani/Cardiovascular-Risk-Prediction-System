"""Cardio risk modeling project with a CLI interface.

Usage examples:
    python cardio.py train --data cardio_train.csv --sep ";"
    python cardio.py train --data cardio_train.csv --output-dir outputs
    python cardio.py predict --model-path outputs/best_model.pkl --age-years 54 --height 168 \
        --weight 79 --ap-hi 145 --ap-lo 92 --cholesterol 2 --gluc 1 --smoke 0 --alco 0 --active 1

If no dataset path is provided or the file is missing, a synthetic dataset is generated so the
pipeline can always be executed end-to-end.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from autogluon.tabular import TabularPredictor
from sklearn.datasets import make_classification
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ensemble_models import AutoGluonFinalDecision, ThreeModelEnsemble


RANDOM_STATE = 42
TARGET_COL = "cardio"


@dataclass
class TrainArtifacts:
    best_model_name: str
    best_auc: float
    metrics: pd.DataFrame
    feature_columns: list[str]
    model_path: Path
    metrics_path: Path


class ThreeModelEnsemble:
    """Three-model architecture: LR extractor + RF and GB experts."""

    def __init__(self, random_state: int = RANDOM_STATE) -> None:
        self.random_state = random_state
        self.extractor = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(max_iter=1000, random_state=random_state)),
            ]
        )
        self.rf_model = RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=-1,
        )
        self.gb_model = GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.08,
            max_depth=3,
            random_state=random_state,
        )
        self.gb_weight = 0.6
        self.rf_weight = 0.4
        self.feature_names_: list[str] = []

    def _ensure_dataframe(self, X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X.copy()
        return pd.DataFrame(X, columns=self.feature_names_)

    def _augment_features(self, X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
        X_df = self._ensure_dataframe(X)
        lr_proba = self.extractor.predict_proba(X_df)[:, 1]
        lr_proba_clipped = np.clip(lr_proba, 1e-6, 1 - 1e-6)

        X_aug = X_df.copy()
        X_aug["lr_extract_proba"] = lr_proba
        X_aug["lr_extract_logit"] = np.log(lr_proba_clipped / (1 - lr_proba_clipped))
        return X_aug

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "ThreeModelEnsemble":
        self.feature_names_ = list(X.columns)

        X_core, X_blend, y_core, y_blend = train_test_split(
            X,
            y,
            test_size=0.2,
            stratify=y,
            random_state=self.random_state,
        )

        self.extractor.fit(X_core, y_core)

        X_core_aug = self._augment_features(X_core)
        self.rf_model.fit(X_core_aug, y_core)
        self.gb_model.fit(X_core_aug, y_core)

        X_blend_aug = self._augment_features(X_blend)
        rf_blend = self.rf_model.predict_proba(X_blend_aug)[:, 1]
        gb_blend = self.gb_model.predict_proba(X_blend_aug)[:, 1]

        best_auc = -1.0
        best_gb_weight = self.gb_weight
        for w in np.linspace(0.4, 0.8, 9):
            blend_proba = w * gb_blend + (1 - w) * rf_blend
            auc_score = roc_auc_score(y_blend, blend_proba)
            if auc_score > best_auc:
                best_auc = auc_score
                best_gb_weight = float(w)

        self.gb_weight = best_gb_weight
        self.rf_weight = 1.0 - self.gb_weight

        self.extractor.fit(X, y)
        X_aug_full = self._augment_features(X)
        self.rf_model.fit(X_aug_full, y)
        self.gb_model.fit(X_aug_full, y)
        return self

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        X_aug = self._augment_features(X)
        rf_proba = self.rf_model.predict_proba(X_aug)[:, 1]
        gb_proba = self.gb_model.predict_proba(X_aug)[:, 1]
        final_proba = self.gb_weight * gb_proba + self.rf_weight * rf_proba
        final_proba = np.clip(final_proba, 0.0, 1.0)
        return np.column_stack([1.0 - final_proba, final_proba])

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def _positive_class_probability(proba: pd.DataFrame | np.ndarray) -> np.ndarray:
    if isinstance(proba, pd.DataFrame):
        if 1 in proba.columns:
            return proba[1].to_numpy()
        return proba.iloc[:, -1].to_numpy()
    if proba.ndim == 1:
        return np.asarray(proba)
    return np.asarray(proba)[:, -1]


class AutoGluonFinalDecision:
    """AutoGluon meta-decider trained on three-model ensemble signals."""

    def __init__(
        self,
        base_ensemble: ThreeModelEnsemble | None = None,
        predictor_path: Path | str | None = None,
        random_state: int = RANDOM_STATE,
    ) -> None:
        self.base_ensemble = base_ensemble or ThreeModelEnsemble(random_state=random_state)
        self.predictor_path = Path(predictor_path) if predictor_path is not None else None
        self.random_state = random_state
        self.feature_names_: list[str] = []
        self.meta_feature_names_: list[str] = []
        self._predictor: TabularPredictor | None = None

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_predictor"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._predictor = None

    def _ensure_dataframe(self, X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X.copy()
        return pd.DataFrame(X, columns=self.feature_names_)

    def _build_meta_features(self, X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
        X_df = self._ensure_dataframe(X)[self.feature_names_]

        lr_proba = self.base_ensemble.extractor.predict_proba(X_df)[:, 1]
        lr_proba_clipped = np.clip(lr_proba, 1e-6, 1 - 1e-6)
        base_aug = self.base_ensemble._augment_features(X_df)
        rf_proba = self.base_ensemble.rf_model.predict_proba(base_aug)[:, 1]
        gb_proba = self.base_ensemble.gb_model.predict_proba(base_aug)[:, 1]
        ensemble_proba = self.base_ensemble.predict_proba(X_df)[:, 1]

        meta = X_df.copy()
        meta["lr_extract_proba"] = lr_proba
        meta["lr_extract_logit"] = np.log(lr_proba_clipped / (1 - lr_proba_clipped))
        meta["rf_proba"] = rf_proba
        meta["gb_proba"] = gb_proba
        meta["ensemble_proba"] = ensemble_proba
        meta["probability_gap"] = np.abs(rf_proba - gb_proba)
        meta["probability_mean"] = (rf_proba + gb_proba + ensemble_proba) / 3.0
        meta["ensemble_strength"] = (rf_proba * 0.4) + (gb_proba * 0.6)
        return meta

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        predictor_path: Path,
        time_limit: int = 120,
    ) -> "AutoGluonFinalDecision":
        self.feature_names_ = list(X.columns)
        self.base_ensemble.fit(X, y)

        train_meta = self._build_meta_features(X)
        train_meta[TARGET_COL] = y.values

        predictor_path = Path(predictor_path)
        predictor_path.mkdir(parents=True, exist_ok=True)
        self.predictor_path = predictor_path.resolve()

        self._predictor = TabularPredictor(
            label=TARGET_COL,
            eval_metric="roc_auc",
            path=str(self.predictor_path),
        )
        self._predictor.fit(
            train_meta,
            presets="best_quality",
            time_limit=time_limit,
            verbosity=0,
        )
        return self

    def _load_predictor(self) -> TabularPredictor:
        if self._predictor is None:
            if self.predictor_path is None:
                raise FileNotFoundError("AutoGluon predictor path is not available.")
            self._predictor = TabularPredictor.load(str(self.predictor_path))
        return self._predictor

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        meta = self._build_meta_features(X)
        predictor = self._load_predictor()
        proba_df = predictor.predict_proba(meta)
        proba_pos = _positive_class_probability(proba_df)
        return np.column_stack([1.0 - proba_pos, proba_pos])

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


from ensemble_models import AutoGluonFinalDecision as AutoGluonFinalDecision, ThreeModelEnsemble as ThreeModelEnsemble


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Cardiovascular disease risk modeling interface"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train and evaluate multiple models")
    train_parser.add_argument("--data", type=str, default="", help="Path to dataset CSV")
    train_parser.add_argument("--sep", type=str, default=";", help="CSV separator")
    train_parser.add_argument("--output-dir", type=str, default="outputs", help="Output directory")
    train_parser.add_argument("--test-size", type=float, default=0.2, help="Test split size")

    predict_parser = subparsers.add_parser("predict", help="Predict CVD risk for one person")
    predict_parser.add_argument("--model-path", type=str, required=True, help="Path to saved model")
    predict_parser.add_argument("--age-years", type=float, required=True)
    predict_parser.add_argument("--height", type=float, required=True)
    predict_parser.add_argument("--weight", type=float, required=True)
    predict_parser.add_argument("--ap-hi", type=float, required=True)
    predict_parser.add_argument("--ap-lo", type=float, required=True)
    predict_parser.add_argument("--cholesterol", type=int, choices=[1, 2, 3], required=True)
    predict_parser.add_argument("--gluc", type=int, choices=[1, 2, 3], required=True)
    predict_parser.add_argument("--smoke", type=int, choices=[0, 1], required=True)
    predict_parser.add_argument("--alco", type=int, choices=[0, 1], required=True)
    predict_parser.add_argument("--active", type=int, choices=[0, 1], required=True)

    return parser


def _generate_synthetic_cardio_data(n_samples: int = 5000) -> pd.DataFrame:
    X, y = make_classification(
        n_samples=n_samples,
        n_features=10,
        n_informative=7,
        n_redundant=1,
        n_classes=2,
        class_sep=1.1,
        random_state=RANDOM_STATE,
    )

    df = pd.DataFrame(
        {
            "age": (X[:, 0] * 2500 + 18500).clip(10950, 27375).astype(int),
            "height": (X[:, 1] * 12 + 168).clip(140, 210),
            "weight": (X[:, 2] * 15 + 73).clip(40, 140),
            "ap_hi": (X[:, 3] * 18 + 128).clip(85, 210),
            "ap_lo": (X[:, 4] * 12 + 82).clip(55, 140),
            "cholesterol": np.digitize(X[:, 5], bins=[-0.6, 0.6]) + 1,
            "gluc": np.digitize(X[:, 6], bins=[-0.7, 0.7]) + 1,
            "smoke": (X[:, 7] > 0.4).astype(int),
            "alco": (X[:, 8] > 0.5).astype(int),
            "active": (X[:, 9] > -0.1).astype(int),
            TARGET_COL: y.astype(int),
        }
    )
    return df


def load_dataset(data_path: str, sep: str = ";") -> Tuple[pd.DataFrame, str]:
    if data_path and Path(data_path).exists():
        df = pd.read_csv(data_path, sep=sep)
        source = f"file:{data_path}"
        return df, source

    df = _generate_synthetic_cardio_data()
    source = "synthetic"
    return df, source


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    if "age" in out.columns and "age_years" not in out.columns:
        out["age_years"] = out["age"] / 365.0
    elif "age_years" not in out.columns:
        raise ValueError("Dataset must include either 'age' (days) or 'age_years'.")

    out["BMI"] = out["weight"] / (out["height"] / 100.0) ** 2
    out["is_hypertensive"] = ((out["ap_hi"] >= 140) | (out["ap_lo"] >= 90)).astype(int)
    out["pulse_pressure"] = out["ap_hi"] - out["ap_lo"]
    out["MAP"] = (out["ap_hi"] + 2 * out["ap_lo"]) / 3.0
    out["high_cholesterol"] = (out["cholesterol"] >= 2).astype(int)
    out["high_glucose"] = (out["gluc"] >= 2).astype(int)

    out["risk_factors"] = (
        out["is_hypertensive"]
        + out["high_cholesterol"]
        + out["high_glucose"]
        + out["smoke"].astype(int)
        + (out["BMI"] >= 25).astype(int)
    )

    out["risk_score"] = (
        (out["age_years"] / out["age_years"].max()) * 25
        + ((out["ap_hi"] - 100) / 100).clip(0, 1) * 30
        + (out["cholesterol"] / 3) * 20
        + (out["gluc"] / 3) * 15
        + (out["smoke"].astype(float) * 10)
    ).clip(0, 100)

    return out


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    feature_cols = [
        "age_years",
        "height",
        "weight",
        "BMI",
        "ap_hi",
        "ap_lo",
        "cholesterol",
        "gluc",
        "smoke",
        "alco",
        "active",
        "is_hypertensive",
        "pulse_pressure",
        "MAP",
        "risk_factors",
        "risk_score",
    ]
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required feature columns after engineering: {missing}")
    return feature_cols


def train_models(
    df: pd.DataFrame,
    test_size: float = 0.2,
    output_dir: Path | None = None,
) -> Tuple[Dict[str, Any], pd.DataFrame, list[str]]:
    df = add_engineered_features(df)

    required_cols = ["height", "weight", "ap_hi", "ap_lo", "cholesterol", "gluc", "smoke", "alco", "active", TARGET_COL]
    missing_required = [c for c in required_cols if c not in df.columns]
    if missing_required:
        raise ValueError(f"Dataset missing required columns: {missing_required}")

    feature_cols = get_feature_columns(df)
    X = df[feature_cols]
    y = df[TARGET_COL].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE
    )

    models: Dict[str, Any] = {
        "LogisticRegression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
            ]
        ),
        "RandomForest": Pipeline(
            [
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=12,
                        min_samples_split=5,
                        min_samples_leaf=2,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                )
            ]
        ),
        "GradientBoosting": Pipeline(
            [
                (
                    "model",
                    GradientBoostingClassifier(
                        n_estimators=200,
                        learning_rate=0.08,
                        max_depth=3,
                        random_state=RANDOM_STATE,
                    ),
                )
            ]
        ),
        "ThreeModelEnsemble": ThreeModelEnsemble(random_state=RANDOM_STATE),
    }

    rows = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        rows.append(
            {
                "Model": name,
                "Accuracy": accuracy_score(y_test, y_pred),
                "Precision": precision_score(y_test, y_pred),
                "Recall": recall_score(y_test, y_pred),
                "F1": f1_score(y_test, y_pred),
                "ROC_AUC": roc_auc_score(y_test, y_proba),
            }
        )

    output_dir = output_dir or Path("outputs")
    ag_predictor_path = output_dir / "autogluon_predictor"
    try:
        auto_model = AutoGluonFinalDecision(random_state=RANDOM_STATE)
        auto_model.fit(X_train, y_train, predictor_path=ag_predictor_path, time_limit=120)
        y_pred_auto = auto_model.predict(X_test)
        y_proba_auto = auto_model.predict_proba(X_test)[:, 1]
        models["AutoGluonFinalDecision"] = auto_model
        rows.append(
            {
                "Model": "AutoGluonFinalDecision",
                "Accuracy": accuracy_score(y_test, y_pred_auto),
                "Precision": precision_score(y_test, y_pred_auto),
                "Recall": recall_score(y_test, y_pred_auto),
                "F1": f1_score(y_test, y_pred_auto),
                "ROC_AUC": roc_auc_score(y_test, y_proba_auto),
            }
        )
    except Exception as exc:
        print(f"Warning: AutoGluon final decision training failed: {exc}")

    metrics_df = pd.DataFrame(rows).sort_values("ROC_AUC", ascending=False).reset_index(drop=True)
    return models, metrics_df, feature_cols


def save_outputs(
    models: Dict[str, Any],
    metrics_df: pd.DataFrame,
    feature_columns: list[str],
    output_dir: Path,
) -> TrainArtifacts:
    output_dir.mkdir(parents=True, exist_ok=True)

    auto_best_model_name = str(metrics_df.iloc[0]["Model"])
    auto_best_auc = float(metrics_df.iloc[0]["ROC_AUC"])
    deployed_model_name = "AutoGluonFinalDecision" if "AutoGluonFinalDecision" in models else auto_best_model_name
    deployed_model = models[deployed_model_name]

    ensemble_details: dict[str, Any] = {
        "extractor": "LogisticRegression",
        "expert_models": ["RandomForest", "GradientBoosting"],
        "rf_weight": getattr(getattr(deployed_model, "base_ensemble", deployed_model), "rf_weight", None),
        "gb_weight": getattr(getattr(deployed_model, "base_ensemble", deployed_model), "gb_weight", None),
    }

    model_bundle = {
        "model": deployed_model,
        "feature_columns": feature_columns,
        "model_name": deployed_model_name,
        "bundle_type": "autogluon_final_decision" if deployed_model_name == "AutoGluonFinalDecision" else "best_single_or_ensemble",
        "ensemble_details": ensemble_details,
    }

    model_path = output_dir / "best_model.pkl"
    ensemble_path = output_dir / "ensemble_model.pkl"
    model_dir = output_dir.parent / "Model"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_best_path = model_dir / "best_model.pkl"
    model_ensemble_path = model_dir / "ensemble_model.pkl"
    metrics_path = output_dir / "metrics.csv"
    metadata_path = output_dir / "run_metadata.json"

    joblib.dump(model_bundle, model_path)
    joblib.dump(model_bundle, ensemble_path)
    joblib.dump(model_bundle, model_best_path)
    joblib.dump(model_bundle, model_ensemble_path)
    metrics_df.to_csv(metrics_path, index=False)
    metadata_path.write_text(
        json.dumps(
            {
                "deployed_model": deployed_model_name,
                "deployed_bundle": str(ensemble_path.name),
                "model_folder_bundle": str(model_ensemble_path.name),
                "auto_best_model": auto_best_model_name,
                "auto_best_auc": round(auto_best_auc, 6),
                "feature_columns": feature_columns,
                "architecture": {
                    "extractor": "LogisticRegression",
                    "experts": ["RandomForest", "GradientBoosting"],
                    "final_decider": deployed_model_name,
                    "ensemble_weights": {
                        "rf": ensemble_details["rf_weight"],
                        "gb": ensemble_details["gb_weight"],
                    },
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return TrainArtifacts(
        best_model_name=deployed_model_name,
        best_auc=float(metrics_df.loc[metrics_df["Model"] == deployed_model_name, "ROC_AUC"].iloc[0]),
        metrics=metrics_df,
        feature_columns=feature_columns,
        model_path=model_path,
        metrics_path=metrics_path,
    )


def build_single_row_from_values(
    age_years: float,
    height: float,
    weight: float,
    ap_hi: float,
    ap_lo: float,
    cholesterol: int,
    gluc: int,
    smoke: int,
    alco: int,
    active: int,
) -> pd.DataFrame:
    row = pd.DataFrame(
        [
            {
                "age_years": float(age_years),
                "height": float(height),
                "weight": float(weight),
                "ap_hi": float(ap_hi),
                "ap_lo": float(ap_lo),
                "cholesterol": int(cholesterol),
                "gluc": int(gluc),
                "smoke": int(smoke),
                "alco": int(alco),
                "active": int(active),
            }
        ]
    )

    row["BMI"] = row["weight"] / (row["height"] / 100.0) ** 2
    row["is_hypertensive"] = ((row["ap_hi"] >= 140) | (row["ap_lo"] >= 90)).astype(int)
    row["pulse_pressure"] = row["ap_hi"] - row["ap_lo"]
    row["MAP"] = (row["ap_hi"] + 2 * row["ap_lo"]) / 3.0
    row["high_cholesterol"] = (row["cholesterol"] >= 2).astype(int)
    row["high_glucose"] = (row["gluc"] >= 2).astype(int)
    row["risk_factors"] = (
        row["is_hypertensive"]
        + row["high_cholesterol"]
        + row["high_glucose"]
        + row["smoke"]
        + (row["BMI"] >= 25).astype(int)
    )
    row["risk_score"] = (
        (row["age_years"] / 75.0) * 25
        + ((row["ap_hi"] - 100) / 100).clip(0, 1) * 30
        + (row["cholesterol"] / 3) * 20
        + (row["gluc"] / 3) * 15
        + (row["smoke"] * 10)
    ).clip(0, 100)

    return row


def build_single_row_from_args(args: argparse.Namespace) -> pd.DataFrame:
    return build_single_row_from_values(
        age_years=args.age_years,
        height=args.height,
        weight=args.weight,
        ap_hi=args.ap_hi,
        ap_lo=args.ap_lo,
        cholesterol=args.cholesterol,
        gluc=args.gluc,
        smoke=args.smoke,
        alco=args.alco,
        active=args.active,
    )


def run_train(args: argparse.Namespace) -> int:
    df, source = load_dataset(args.data, args.sep)
    base_dir = Path(__file__).resolve().parent
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = (base_dir / output_dir).resolve()
    models, metrics_df, feature_cols = train_models(df, test_size=args.test_size, output_dir=output_dir)
    artifacts = save_outputs(models, metrics_df, feature_cols, output_dir)

    print("=" * 80)
    print("CARDIO MODEL TRAINING COMPLETE")
    print("=" * 80)
    print(f"Data source   : {source}")
    print(f"Rows, columns : {df.shape}")
    print("Architecture  : LR extractor + RF/GB experts + AutoGluon final decider")
    print(f"Deployed model: {artifacts.best_model_name}")
    print(f"ROC-AUC       : {artifacts.best_auc:.4f}")
    print(f"Model saved   : {artifacts.model_path} (and ensemble_model.pkl)")
    print(f"Model folder  : {(output_dir.parent / 'Model' / 'ensemble_model.pkl')}")
    print(f"Metrics saved : {artifacts.metrics_path}")
    print("\nLeaderboard:")
    print(metrics_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    return 0


def run_predict(args: argparse.Namespace) -> int:
    model_bundle = joblib.load(args.model_path)
    model = model_bundle["model"]
    feature_columns = model_bundle["feature_columns"]
    model_name = model_bundle.get("model_name", "Unknown")

    row = build_single_row_from_args(args)
    X = row[feature_columns]

    proba = float(model.predict_proba(X)[:, 1][0])
    pred = int(proba >= 0.5)
    label = "High CVD risk" if pred == 1 else "Low CVD risk"

    print("=" * 80)
    print("CARDIO RISK PREDICTION")
    print("=" * 80)
    print(f"Model used        : {model_name}")
    print(f"Predicted class   : {pred} ({label})")
    print(f"Risk probability  : {proba:.4f}")
    print(f"Confidence margin : {abs(proba - 0.5):.4f}")

    return 0


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "train":
        return run_train(args)

    if args.command == "predict":
        return run_predict(args)

    parser.error("Unknown command")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
