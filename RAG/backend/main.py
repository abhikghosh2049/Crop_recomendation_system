# backend/main.py
"""
FastAPI backend for the Crop AI Decision Support System.

Endpoints
---------
GET  /             — health check
GET  /crops        — list known crop types
POST /predict      — predict yield + risk from user inputs
POST /optimize     — run NSGA-II optimization for a crop
"""
import sys, os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from utils.config import N_SIMULATIONS
from backend.model_loader import get_artifacts
from backend.predictor import predict_yield
from backend.climate_simulation import run_climate_simulation
from backend.optimizer import run_optimization


# ── App setup ──────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Crop AI Decision Support API",
    description="XGBoost yield prediction + Monte Carlo risk + NSGA-II optimisation",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request / response schemas ─────────────────────────────────────────────────

class PredictRequest(BaseModel):
    N:           float = Field(..., ge=0,   le=140,  description="Nitrogen (mg/kg)")
    P:           float = Field(..., ge=5,   le=145,  description="Phosphorus (mg/kg)")
    K:           float = Field(..., ge=5,   le=205,  description="Potassium (mg/kg)")
    temperature: float = Field(..., ge=8,   le=44,   description="Temperature (°C)")
    humidity:    float = Field(..., ge=14,  le=100,  description="Relative humidity (%)")
    ph:          float = Field(..., ge=3.5, le=10,   description="Soil pH")
    rainfall:    float = Field(..., ge=20,  le=300,  description="Rainfall (mm)")
    crop:        str   = Field(...,                  description="Crop type")
    n_simulations: int = Field(N_SIMULATIONS, ge=10, le=2000)


class PredictResponse(BaseModel):
    yield_:       float = Field(..., alias="yield")
    risk_score:   float
    mean_yield:   float
    std_yield:    float
    percentile_5: float
    percentile_95: float

    class Config:
        populate_by_name = True


class OptimizeRequest(BaseModel):
    crop:       str   = Field(...,           description="Crop type to optimise for")
    preference: str   = Field("balanced",    description="max_yield | max_profit | balanced")
    pop_size:   int   = Field(50,  ge=10, le=200)
    n_gen:      int   = Field(30,  ge=5,  le=200)
    n_sim:      int   = Field(30,  ge=10, le=200)


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {"status": "ok", "message": "Crop AI Decision Support API is running."}


@app.get("/crops")
def list_crops():
    arts = get_artifacts()
    return {"crops": arts.classes}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    arts = get_artifacts()
    if req.crop not in arts.classes:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown crop '{req.crop}'. Known: {arts.classes}",
        )

    base_yield = predict_yield(
        req.N, req.P, req.K,
        req.temperature, req.humidity,
        req.ph, req.rainfall, req.crop,
    )

    sim = run_climate_simulation(
        req.N, req.P, req.K,
        req.temperature, req.humidity,
        req.ph, req.rainfall, req.crop,
        n_simulations=req.n_simulations,
    )

    return {
        "yield":         base_yield,
        "risk_score":    sim["risk_score"],
        "mean_yield":    sim["mean_yield"],
        "std_yield":     sim["std_yield"],
        "percentile_5":  sim["percentile_5"],
        "percentile_95": sim["percentile_95"],
    }


@app.post("/optimize")
def optimize(req: OptimizeRequest):
    arts = get_artifacts()
    if req.crop not in arts.classes:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown crop '{req.crop}'. Known: {arts.classes}",
        )

    if req.preference not in ("max_yield", "max_profit", "balanced"):
        raise HTTPException(
            status_code=422,
            detail="preference must be 'max_yield', 'max_profit', or 'balanced'",
        )

    result = run_optimization(
        crop=req.crop,
        preference=req.preference,
        pop_size=req.pop_size,
        n_gen=req.n_gen,
        n_sim=req.n_sim,
    )
    return result


# ── Dev entry point ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    from utils.config import API_HOST, API_PORT
    uvicorn.run("backend.main:app", host=API_HOST, port=API_PORT, reload=True)
