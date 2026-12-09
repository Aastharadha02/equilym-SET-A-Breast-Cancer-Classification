"""FastAPI prediction service for the Breast Cancer Classification pipeline.

Educational ML project — not a clinically validated diagnostic tool.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
import math
from pathlib import Path
from typing import Any, AsyncIterator, List, Optional

import joblib
from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from src.preprocessing import EXPECTED_FEATURE_COUNT, TARGET_LABELS, validate_features

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "model.joblib"

_cached_model: Optional[Any] = None


def get_model() -> Any:
    """Load and cache the trained joblib pipeline."""
    global _cached_model
    if _cached_model is None:
        if not MODEL_PATH.exists():
            raise RuntimeError(
                f"Trained model artifact not found at '{MODEL_PATH}'. Run 'python train.py' first."
            )
        _cached_model = joblib.load(MODEL_PATH)
    return _cached_model


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Load the serialized model pipeline on server startup."""
    get_model()
    yield


app = FastAPI(
    title="Breast Cancer Classification API",
    description=(
        "Educational binary classification API (0 = Malignant, 1 = Benign) using a "
        "saved Scikit-learn StandardScaler + Logistic Regression pipeline. "
        "Not intended for clinical diagnosis."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


def _sanitize_json_value(value: Any) -> Any:
    """Convert non-finite floats (NaN, Inf) to strings so 422 JSON serialization never crashes."""
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return str(value)
    if isinstance(value, dict):
        return {k: _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize_json_value(item) for item in value]
    if isinstance(value, tuple):
        return [_sanitize_json_value(item) for item in value]
    return value


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    _request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Return a clean HTTP 422 response even when invalid inputs include NaN/Infinity."""
    sanitized = jsonable_encoder(_sanitize_json_value(exc.errors()))
    return JSONResponse(status_code=422, content={"detail": sanitized})


class PredictionRequest(BaseModel):
    """Request schema requiring exactly 30 ordered finite numerical features."""

    model_config = {
        "json_schema_extra": {
            "example": {
                "features": [
                    11.13, 16.62, 70.47, 381.1, 0.08151, 0.03834, 0.01369, 0.0137, 0.1511, 0.06148,
                    0.1415, 0.9671, 0.968, 9.704, 0.005883, 0.006263, 0.009398, 0.006189, 0.02009, 0.002377,
                    11.68, 20.29, 74.35, 421.1, 0.103, 0.06219, 0.0458, 0.04044, 0.2383, 0.07083,
                ]
            }
        }
    }

    features: List[Any] = Field(
        ...,
        description=f"Ordered list of exactly {EXPECTED_FEATURE_COUNT} numerical features.",
    )

    @field_validator("features")
    @classmethod
    def check_features(cls, value: List[Any]) -> List[float]:
        # Validate count, missing values, booleans/strings, and non-finite numbers strictly
        df = validate_features(value, allow_numeric_strings=False)
        return [float(x) for x in df.iloc[0].tolist()]


class ClassProbabilities(BaseModel):
    """Predicted class probabilities."""

    malignant: float
    benign: float


class PredictionResponse(BaseModel):
    """Structured prediction response."""

    prediction: str
    predicted_class: int
    probabilities: ClassProbabilities
    disclaimer: str


@app.get("/health")
def health_check() -> dict:
    """Health check endpoint reporting service and model readiness."""
    try:
        model = get_model()
        if not hasattr(model, "predict") or not hasattr(model, "predict_proba"):
            raise RuntimeError("Loaded model object does not implement predict/predict_proba.")
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Service unhealthy: trained model failed to load ({exc}).",
        ) from exc

    return {
        "status": "healthy",
        "model_loaded": True,
        "expected_features": EXPECTED_FEATURE_COUNT,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> PredictionResponse:
    """Predict Malignant (0) or Benign (1) from 30 ordered numerical features."""
    try:
        model = get_model()
        features_df = validate_features(request.features, allow_numeric_strings=False)
        predicted_class = int(model.predict(features_df)[0])
        probabilities = model.predict_proba(features_df)[0]

        class_to_idx = {int(cls): idx for idx, cls in enumerate(model.classes_)}
        prob_malignant = round(float(probabilities[class_to_idx[0]]), 6)
        prob_benign = round(float(probabilities[class_to_idx[1]]), 6)

        return PredictionResponse(
            prediction=TARGET_LABELS[predicted_class],
            predicted_class=predicted_class,
            probabilities=ClassProbabilities(
                malignant=prob_malignant,
                benign=prob_benign,
            ),
            disclaimer="Educational demonstration only; not a clinically validated diagnostic tool.",
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}") from exc

