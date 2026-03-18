# tests/test_system.py
"""
Automated tests for feature engineering, predictor, climate simulation,
and FastAPI endpoints.

Run:
    pytest tests/ -v
"""
import sys, os
import numpy as np
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)


# ── Feature engineering ────────────────────────────────────────────────────────

from training.feature_engineering import (
    fertility_index, water_index, soil_health, climate_stress,
    build_single_input,
)
from backend.model_loader import get_artifacts


def test_fertility_index():
    assert fertility_index(60, 40, 20) == pytest.approx(40.0)


def test_water_index():
    assert water_index(100, 80) == pytest.approx(80.0)


def test_soil_health():
    fi = fertility_index(60, 40, 20)
    assert soil_health(6.5, fi) == pytest.approx(6.5 * 40.0)


def test_climate_stress_above():
    assert climate_stress(30) == pytest.approx(5.0)


def test_climate_stress_below():
    assert climate_stress(20) == pytest.approx(5.0)


def test_climate_stress_optimal():
    assert climate_stress(25) == pytest.approx(0.0)


# ── Model artifacts ────────────────────────────────────────────────────────────

def test_model_loads():
    arts = get_artifacts()
    assert arts.model   is not None
    assert arts.scaler  is not None
    assert arts.encoder is not None
    assert len(arts.classes) > 0


# ── Predictor ──────────────────────────────────────────────────────────────────

from backend.predictor import predict_yield


def test_predict_yield_returns_float():
    arts = get_artifacts()
    crop = arts.classes[0]
    y = predict_yield(60, 40, 40, 25, 70, 6.5, 120, crop)
    assert isinstance(y, float)
    assert y > 0


# ── Climate simulation ─────────────────────────────────────────────────────────

from backend.climate_simulation import run_climate_simulation


def test_risk_score_range():
    arts  = get_artifacts()
    crop  = arts.classes[0]
    result = run_climate_simulation(60, 40, 40, 25, 70, 6.5, 120, crop, n_simulations=50)
    assert 0.0 <= result["risk_score"] <= 1.0
    assert result["percentile_5"] <= result["mean_yield"] <= result["percentile_95"]


def test_simulation_yields_count():
    arts  = get_artifacts()
    crop  = arts.classes[0]
    result = run_climate_simulation(60, 40, 40, 25, 70, 6.5, 120, crop, n_simulations=20)
    assert len(result["simulated_yields"]) == 20


# ── FastAPI endpoints ──────────────────────────────────────────────────────────

from fastapi.testclient import TestClient
from backend.main import app

client = TestClient(app)


def test_root():
    r = client.get("/")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_list_crops():
    r = client.get("/crops")
    assert r.status_code == 200
    assert len(r.json()["crops"]) > 0


def test_predict_endpoint():
    arts = get_artifacts()
    crop = arts.classes[0]
    payload = dict(
        N=60, P=40, K=40,
        temperature=25, humidity=70,
        ph=6.5, rainfall=120,
        crop=crop, n_simulations=50,
    )
    r = client.post("/predict", json=payload)
    assert r.status_code == 200
    data = r.json()
    assert "yield" in data
    assert "risk_score" in data


def test_predict_unknown_crop():
    payload = dict(
        N=60, P=40, K=40,
        temperature=25, humidity=70,
        ph=6.5, rainfall=120,
        crop="unknowncrop123", n_simulations=20,
    )
    r = client.post("/predict", json=payload)
    assert r.status_code == 422
