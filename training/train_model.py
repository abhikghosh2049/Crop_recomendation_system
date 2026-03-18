# training/train_model.py
"""
Full training pipeline for the crop yield prediction model.

Usage
-----
    python -m training.train_model          # from project root
    python training/train_model.py          # from project root

The script:
  1. Loads Crop_recommendation.csv
  2. Synthesises a 'yield' target column (if absent) from domain rules
  3. Engineers features
  4. Trains an XGBoost regressor
  5. Evaluates on a held-out test set
  6. Saves model, scaler, and label-encoder to models/
"""

import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

# ── Path bootstrap (works when run as script or as module) ────────────────────
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.paths import DATA_PATH, MODEL_PATH, SCALER_PATH, ENCODER_PATH, MODELS_DIR
from training.feature_engineering import engineer_features, FEATURE_COLS


# ── Synthetic yield helper ─────────────────────────────────────────────────────

def synthesise_yield(df: pd.DataFrame) -> pd.Series:
    """
    Generate a realistic synthetic yield target when a real yield column is
    absent from the dataset.  The formula is intentionally noisy so the model
    must generalise.
    """
    rng = np.random.default_rng(42)

    base = (
        0.30 * df["N"]
        + 0.25 * df["P"]
        + 0.20 * df["K"]
        + 0.15 * df["rainfall"] / 10
        + 0.10 * df["humidity"]
        - 2.0  * np.abs(df["temperature"] - 25)
        - 5.0  * np.abs(df["ph"] - 6.5)
        + 40.0
    ).clip(lower=10)

    noise = rng.normal(0, base * 0.08)
    return (base + noise).clip(lower=5).rename("yield")


# ── Main pipeline ──────────────────────────────────────────────────────────────

def train():
    print("=" * 60)
    print("  Crop Yield Prediction — Training Pipeline")
    print("=" * 60)

    # 1. Load data
    print(f"\n[1/6] Loading dataset from {DATA_PATH} …")
    df = pd.read_csv(DATA_PATH)
    print(f"      Rows: {len(df):,}  |  Columns: {list(df.columns)}")

    # 2. Build yield target
    if "yield" not in df.columns:
        print("\n[2/6] 'yield' column not found — synthesising target …")
        df["yield"] = synthesise_yield(df)
    else:
        print("\n[2/6] 'yield' column found in dataset.")

    # 3. Feature engineering
    print("\n[3/6] Engineering features …")
    df, encoder = engineer_features(df, fit_encoder=True)
    print(f"      Features used: {FEATURE_COLS}")

    X = df[FEATURE_COLS].values
    y = df["yield"].values

    # 4. Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 5. Scale
    print("\n[4/6] Scaling features …")
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    # 6. Train XGBoost
    print("\n[5/6] Training XGBoost regressor …")
    model = XGBRegressor(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    )
    model.fit(X_train_s, y_train)

    # Evaluate
    y_pred = model.predict(X_test_s)
    rmse   = np.sqrt(mean_squared_error(y_test, y_pred))
    r2     = r2_score(y_test, y_pred)
    print(f"      RMSE : {rmse:.4f}")
    print(f"      R²   : {r2:.4f}")

    # 7. Save artifacts
    print(f"\n[6/6] Saving artifacts to {MODELS_DIR} …")
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(model,   MODEL_PATH)
    joblib.dump(scaler,  SCALER_PATH)
    joblib.dump(encoder, ENCODER_PATH)
    print(f"      ✓  xgb_model.pkl")
    print(f"      ✓  scaler.pkl")
    print(f"      ✓  label_encoder.pkl")
    print(f"\nKnown crops : {list(encoder.classes_)}\n")
    print("Training complete.\n")


if __name__ == "__main__":
    train()
