# backend/climate_simulation.py
"""
Monte Carlo climate simulation for yield risk estimation.

Each simulation perturbs:
  temperature += Normal(0, 2)
  rainfall    *= Uniform(0.8, 1.2)
  humidity    *= Uniform(0.9, 1.1)
"""
import sys, os
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.config import N_SIMULATIONS
from backend.predictor import predict_yield


def run_climate_simulation(
    n: float, p: float, k: float,
    temperature: float, humidity: float,
    ph: float, rainfall: float, crop: str,
    n_simulations: int = N_SIMULATIONS,
    seed: int = 0,
) -> dict:
    """
    Run Monte Carlo yield simulations by perturbing climate variables.

    Returns
    -------
    dict with keys:
        mean_yield   : float
        std_yield    : float
        risk_score   : float  (CV = std / mean)
        percentile_5 : float  (worst-case 5th percentile)
        percentile_95: float  (best-case 95th percentile)
        simulated_yields: list[float]
    """
    rng = np.random.default_rng(seed)

    temp_perturbations     = rng.normal(0, 2,    n_simulations)
    rainfall_perturbations = rng.uniform(0.8, 1.2, n_simulations)
    humidity_perturbations = rng.uniform(0.9, 1.1, n_simulations)

    yields = []
    for i in range(n_simulations):
        t_sim = temperature + temp_perturbations[i]
        r_sim = rainfall    * rainfall_perturbations[i]
        h_sim = min(humidity * humidity_perturbations[i], 100.0)

        y = predict_yield(n, p, k, t_sim, h_sim, ph, r_sim, crop)
        yields.append(y)

    yields_arr = np.array(yields)
    mean  = float(yields_arr.mean())
    std   = float(yields_arr.std())
    risk  = float(std / mean) if mean != 0 else 0.0

    return {
        "mean_yield":    mean,
        "std_yield":     std,
        "risk_score":    round(risk, 4),
        "percentile_5":  float(np.percentile(yields_arr, 5)),
        "percentile_95": float(np.percentile(yields_arr, 95)),
        "simulated_yields": yields_arr.tolist(),
    }
