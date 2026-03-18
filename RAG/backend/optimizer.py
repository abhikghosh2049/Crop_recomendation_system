# backend/optimizer.py
"""
Multi-objective optimization using NSGA-II (via pymoo).

Objectives
----------
  - Maximize yield   → minimise  -yield
  - Maximize profit  → minimise  -profit
  - Minimize risk    → minimise   risk_score

Decision variables (continuous)
---------------------------------
  x[0] = N           [0, 140]
  x[1] = P           [5,  145]
  x[2] = K           [5,  205]
  x[3] = temperature [8,   44]
  x[4] = humidity    [14,  100]
  x[5] = ph          [3.5, 10]
  x[6] = rainfall    [20,  300]
"""
import sys, os
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from pymoo.core.problem import ElementwiseProblem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from pymoo.termination import get_termination

from utils.config import NSGA2_POP_SIZE, NSGA2_N_GEN
from utils.pricing import estimate_profit
from backend.predictor import predict_yield
from backend.climate_simulation import run_climate_simulation


# ── Problem definition ─────────────────────────────────────────────────────────

class CropOptimizationProblem(ElementwiseProblem):
    def __init__(self, crop: str, n_sim: int = 100):
        super().__init__(
            n_var=7,
            n_obj=3,
            xl=np.array([0,   5,   5,  8,  14, 3.5,  20]),
            xu=np.array([140, 145, 205, 44, 100, 10, 300]),
        )
        self.crop  = crop
        self.n_sim = n_sim

    def _evaluate(self, x, out, *args, **kwargs):
        n, p, k, temp, hum, ph, rain = x

        y = predict_yield(n, p, k, temp, hum, ph, rain, self.crop)

        sim = run_climate_simulation(
            n, p, k, temp, hum, ph, rain, self.crop,
            n_simulations=self.n_sim,
        )
        risk   = sim["risk_score"]
        profit = estimate_profit(y, self.crop)

        # pymoo minimises, so negate objectives we want to maximise
        out["F"] = [-y, -profit, risk]


# ── Public API ─────────────────────────────────────────────────────────────────

def run_optimization(
    crop: str,
    preference: str = "balanced",   # "max_yield" | "max_profit" | "balanced"
    pop_size: int = NSGA2_POP_SIZE,
    n_gen:    int = NSGA2_N_GEN,
    n_sim:    int = 50,
    seed:     int = 42,
) -> dict:
    """
    Run NSGA-II and return the best solution according to `preference`.

    Returns
    -------
    dict with keys: N, P, K, temperature, humidity, ph, rainfall,
                    yield, profit, risk_score, pareto_size
    """
    problem = CropOptimizationProblem(crop=crop, n_sim=n_sim)

    algorithm  = NSGA2(pop_size=pop_size)
    termination = get_termination("n_gen", n_gen)

    result = minimize(
        problem, algorithm, termination,
        seed=seed, verbose=False,
    )

    F = result.F   # shape (n_pareto, 3)  — [−yield, −profit, risk]
    X = result.X   # shape (n_pareto, 7)

    # Select solution from Pareto front based on preference
    if preference == "max_yield":
        idx = np.argmin(F[:, 0])           # most negative −yield = highest yield
    elif preference == "max_profit":
        idx = np.argmin(F[:, 1])
    else:  # balanced: minimise sum of normalised objectives
        F_norm = (F - F.min(0)) / (F.ptp(0) + 1e-9)
        idx = np.argmin(F_norm.sum(axis=1))

    best_x = X[idx]
    n, p, k, temp, hum, ph, rain = best_x

    best_yield  = -F[idx, 0]
    best_profit = -F[idx, 1]
    best_risk   =  F[idx, 2]

    return {
        "N":           round(float(n),    2),
        "P":           round(float(p),    2),
        "K":           round(float(k),    2),
        "temperature": round(float(temp), 2),
        "humidity":    round(float(hum),  2),
        "ph":          round(float(ph),   2),
        "rainfall":    round(float(rain), 2),
        "yield":       round(best_yield,  4),
        "profit":      round(best_profit, 2),
        "risk_score":  round(best_risk,   4),
        "pareto_size": int(len(F)),
    }
