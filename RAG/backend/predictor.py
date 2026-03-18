# backend/predictor.py
"""Single-point yield prediction using trained XGBoost model."""
import sys, os
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from backend.model_loader import get_artifacts
from training.feature_engineering import build_single_input


def predict_yield(n: float, p: float, k: float,
                  temperature: float, humidity: float,
                  ph: float, rainfall: float, crop: str) -> float:
    """
    Predict crop yield for a single set of inputs.

    Returns
    -------
    Predicted yield (float)
    """
    arts = get_artifacts()

    features = build_single_input(
        n, p, k, temperature, humidity, ph, rainfall, crop, arts.encoder
    ).reshape(1, -1)

    features_scaled = arts.scaler.transform(features)
    prediction      = arts.model.predict(features_scaled)[0]
    return float(prediction)
