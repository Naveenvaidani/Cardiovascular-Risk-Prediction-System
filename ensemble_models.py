from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from autogluon.tabular import TabularPredictor
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
TARGET_COL = "cardio"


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
    if getattr(proba, "ndim", 1) == 1:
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