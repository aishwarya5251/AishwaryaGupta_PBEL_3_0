from typing import List, Optional

from pydantic import BaseModel, Field, create_model

from .preprocessing import FEATURE_ORDER

# Dynamically build a Transaction model with one required float field per
# feature (Time, V1..V28, Amount) so we can't silently drift from FEATURE_ORDER.
_fields = {name: (float, Field(..., description=f"{name} feature value")) for name in FEATURE_ORDER}
Transaction = create_model("Transaction", **_fields)


class PredictionResponse(BaseModel):
    fraud_probability: float
    is_fraud: bool
    threshold: float
    demo_mode: bool = Field(
        description="True if the Amount feature was not re-scaled because no "
        "fitted scaler artifact was found (see preprocessing.py docstring)."
    )


class BatchPredictionRequest(BaseModel):
    transactions: List[Transaction]


class BatchPredictionResponse(BaseModel):
    results: List[PredictionResponse]
    fraud_count: int
    total_count: int
    fraud_percentage: float


class HealthResponse(BaseModel):
    model_config = {"protected_namespaces": ()}

    status: str
    model_loaded: bool
    model_name: str
    demo_mode: bool


class ModelMetrics(BaseModel):
    model_config = {"protected_namespaces": ()}

    model_name: str
    precision: Optional[float] = None
    recall: Optional[float] = None
    f1_score: Optional[float] = None
    auc: Optional[float] = None
    notes: Optional[str] = None


class FeatureImportanceItem(BaseModel):
    feature: str
    importance: float
    importance_pct: float


class FeatureContribution(BaseModel):
    feature: str
    value: float
    shap_value: float
    direction: str


class ExplanationResponse(BaseModel):
    fraud_probability: float
    is_fraud: bool
    threshold: float
    demo_mode: bool
    base_value: float
    top_features: List[FeatureContribution]
