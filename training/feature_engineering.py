# training/feature_engineering.py
"""
Feature engineering for the crop yield prediction system.
All transformations are pure functions so they can be reused in inference.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder


# ── Derived feature functions ──────────────────────────────────────────────────

def fertility_index(n: float, p: float, k: float) -> float:
    """Average macro-nutrient level as a soil fertility proxy."""
    return (n + p + k) / 3.0


def water_index(rainfall: float, humidity: float) -> float:
    """Combined water availability indicator."""
    return rainfall * humidity / 100.0


def soil_health(ph: float, fert_idx: float) -> float:
    """Interaction between soil pH and fertility."""
    return ph * fert_idx


def climate_stress(temperature: float, optimal: float = 25.0) -> float:
    """Absolute deviation from the optimal growing temperature."""
    return abs(temperature - optimal)


# ── DataFrame-level engineering ────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame,
                      encoder: LabelEncoder | None = None,
                      fit_encoder: bool = False) -> tuple[pd.DataFrame, LabelEncoder]:
    """
    Add derived features and encode the crop label.

    Parameters
    ----------
    df           : raw DataFrame with columns N, P, K, temperature, humidity, ph, rainfall, label
    encoder      : pre-fitted LabelEncoder (pass None to create a new one)
    fit_encoder  : if True, fit the encoder on this data

    Returns
    -------
    (engineered DataFrame, fitted/passed encoder)
    """
    df = df.copy()

    df["fertility_index"] = fertility_index(df["N"], df["P"], df["K"])
    df["water_index"]     = water_index(df["rainfall"], df["humidity"])
    df["soil_health"]     = soil_health(df["ph"], df["fertility_index"])
    df["climate_stress"]  = df["temperature"].apply(climate_stress)

    if encoder is None:
        encoder = LabelEncoder()

    if fit_encoder:
        df["crop_encoded"] = encoder.fit_transform(df["label"])
    else:
        df["crop_encoded"] = encoder.transform(df["label"])

    return df, encoder


FEATURE_COLS = [
    "N", "P", "K",
    "temperature", "humidity", "ph", "rainfall",
    "fertility_index", "water_index", "soil_health",
    "climate_stress", "crop_encoded",
]


def build_single_input(n: float, p: float, k: float,
                       temperature: float, humidity: float,
                       ph: float, rainfall: float,
                       crop: str, encoder: LabelEncoder) -> np.ndarray:
    """
    Build a single model-ready feature vector from raw inputs.

    Parameters
    ----------
    n, p, k       : macro-nutrients
    temperature   : °C
    humidity      : %
    ph            : soil pH
    rainfall      : mm
    crop          : crop name (must be known to the encoder)
    encoder       : fitted LabelEncoder

    Returns
    -------
    1-D numpy array with FEATURE_COLS ordering
    """
    fi  = fertility_index(n, p, k)
    wi  = water_index(rainfall, humidity)
    sh  = soil_health(ph, fi)
    cs  = climate_stress(temperature)
    enc = encoder.transform([crop])[0]

    return np.array([n, p, k, temperature, humidity, ph, rainfall,
                     fi, wi, sh, cs, enc], dtype=float)
