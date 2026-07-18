from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import joblib
import pandas as pd

from .preprocessing import Preprocessor, FEATURE_ORDER

# SHAP is a heavyweight import (pulls in numba/llvmlite on first use), so it's
# imported lazily inside ModelService.explain_one() rather than at module
# load time. That keeps /health and every other endpoint fast even if a
# client never calls /predict/explain.

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "fraud_model.pkl"
METADATA_PATH = ARTIFACTS_DIR / "model_metadata.json"

DEFAULT_THRESHOLD = 0.5


class ModelService:
    """
    Loads the best available model. "Best available" today means the single
    shipped fraud_model.pkl, but this is structured so that if you drop in a
    better artifact (e.g. after running train_pipeline.py with
    RandomOverSampler, per model_metadata.json's recommendation) and update
    model_metadata.json's `shipped_model.file`, the service will pick it up
    with no code changes.
    """

    def __init__(self, model_path: Path = MODEL_PATH, metadata_path: Path = METADATA_PATH):
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model artifact not found at {model_path}. "
                "Copy fraud_model.pkl into backend/artifacts/ or run train_pipeline.py."
            )
        self.model = joblib.load(model_path)
        self.preprocessor = Preprocessor()
        self.metadata = self._load_metadata(metadata_path)
        self.threshold = DEFAULT_THRESHOLD
        self._explainer = None  # built lazily on first /predict/explain call

    @staticmethod
    def _load_metadata(path: Path) -> dict:
        if path.exists():
            with open(path) as f:
                return json.load(f)
        return {}

    @property
    def model_name(self) -> str:
        return self.metadata.get("shipped_model", {}).get("algorithm", type(self.model).__name__)

    @property
    def demo_mode(self) -> bool:
        return self.preprocessor.demo_mode

    def predict_one(self, row: dict) -> dict:
        X = self.preprocessor.transform_row(row)
        proba = float(self.model.predict_proba(X)[0][1])
        return {
            "fraud_probability": proba,
            "is_fraud": proba >= self.threshold,
            "threshold": self.threshold,
            "demo_mode": self.demo_mode,
        }

    def predict_batch(self, rows: list[dict]) -> list[dict]:
        df = pd.DataFrame(rows)
        X = self.preprocessor.transform(df)
        probas = self.model.predict_proba(X)[:, 1]
        return [
            {
                "fraud_probability": float(p),
                "is_fraud": bool(p >= self.threshold),
                "threshold": self.threshold,
                "demo_mode": self.demo_mode,
            }
            for p in probas
        ]

    def predict_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Used by the CSV-upload endpoint. Returns the original df with
        fraud_probability / is_fraud columns appended."""
        X = self.preprocessor.transform(df)
        probas = self.model.predict_proba(X)[:, 1]
        out = df.copy()
        out["fraud_probability"] = probas
        out["is_fraud"] = probas >= self.threshold
        return out

    def feature_importance(self) -> list[dict]:
        """LightGBM's own split-based importances (model.feature_importances_).
        Not SHAP -- cheap, always available, good for a global ranking view."""
        importances = getattr(self.model, "feature_importances_", None)
        if importances is None:
            return []
        total = float(sum(importances)) or 1.0
        ranked = sorted(
            zip(FEATURE_ORDER, importances), key=lambda pair: pair[1], reverse=True
        )
        return [
            {
                "feature": name,
                "importance": float(score),
                "importance_pct": float(score) / total * 100,
            }
            for name, score in ranked
        ]

    def _get_explainer(self):
        if self._explainer is None:
            import shap  # lazy import -- heavy, only needed for /predict/explain

            self._explainer = shap.TreeExplainer(self.model)
        return self._explainer

    def explain_one(self, row: dict, top_k: int = 8) -> dict:
        """Real SHAP (TreeExplainer) values for a single transaction.

        Caveat: this explains whatever model is currently loaded. Until
        train_pipeline.py is run against the real dataset, that's the
        baseline model flagged as underperforming in /model/metrics -- the
        explanation is real, it's just explaining a weak model's reasoning.
        """
        X = self.preprocessor.transform_row(row)
        explainer = self._get_explainer()
        raw = explainer.shap_values(X)

        # TreeExplainer returns different shapes depending on shap/lightgbm
        # version (list-per-class vs single 2D array for binary classifiers).
        if isinstance(raw, list):
            shap_row = raw[1][0]
            base_value = explainer.expected_value[1]
        else:
            shap_row = raw[0]
            base_value = explainer.expected_value
            if hasattr(base_value, "__len__"):
                base_value = base_value[-1]

        contributions = sorted(
            zip(FEATURE_ORDER, X.iloc[0].tolist(), [float(v) for v in shap_row]),
            key=lambda item: abs(item[2]),
            reverse=True,
        )[:top_k]

        proba = float(self.model.predict_proba(X)[0][1])
        return {
            "fraud_probability": proba,
            "is_fraud": proba >= self.threshold,
            "threshold": self.threshold,
            "demo_mode": self.demo_mode,
            "base_value": float(base_value),
            "top_features": [
                {
                    "feature": name,
                    "value": float(value),
                    "shap_value": shap_value,
                    "direction": "increases_risk" if shap_value > 0 else "decreases_risk",
                }
                for name, value, shap_value in contributions
            ],
        }


_service: Optional[ModelService] = None


def get_model_service() -> ModelService:
    global _service
    if _service is None:
        _service = ModelService()
    return _service
