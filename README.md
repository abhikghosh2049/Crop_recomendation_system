# 🌾 Crop AI Decision Support System

![CI](https://github.com/your-username/crop_ai_system/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.11+-blue)
![License](https://img.shields.io/badge/license-MIT-green)

A full end-to-end AI system that predicts crop yield from soil and weather data,
estimates climate risk via Monte Carlo simulation, and optimises farming decisions
using multi-objective NSGA-II optimisation.

---

## 📌 Table of Contents

- [System Overview](#system-overview)
- [Architecture](#architecture)
- [Features](#features)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
- [Step-by-Step Setup](#step-by-step-setup)
- [API Reference](#api-reference)
- [Running Tests](#running-tests)
- [Configuration](#configuration)
- [Contributing](#contributing)
- [License](#license)

---

## System Overview

```
User Inputs  →  Streamlit Dashboard  →  FastAPI Backend
                                               │
                                    ┌──────────┼──────────┐
                              Feature Eng.  XGBoost   NSGA-II
                                               │
                                     Climate Simulation
                                               │
                                    Recommended Strategy
```

| Component | Technology |
|---|---|
| Yield Prediction | XGBoost Regressor |
| Feature Engineering | Derived soil & climate indices |
| Risk Estimation | Monte Carlo simulation (500 scenarios) |
| Optimisation | NSGA-II (pymoo) — 3-objective |
| Backend API | FastAPI + Uvicorn |
| Frontend | Streamlit + Plotly |

---

## Architecture

```
crop_ai_system/
├── backend/
│   ├── main.py               # FastAPI app (routes)
│   ├── predictor.py          # Single-point yield prediction
│   ├── climate_simulation.py # Monte Carlo risk estimation
│   ├── optimizer.py          # NSGA-II multi-objective engine
│   └── model_loader.py       # Singleton model artifact loader
│
├── training/
│   ├── train_model.py        # Full training pipeline
│   └── feature_engineering.py # Feature derivation functions
│
├── frontend/
│   └── app.py                # Streamlit dashboard
│
├── data/
│   └── Crop_recommendation.csv
│
├── models/                   # Saved after training (git-ignored)
│   ├── xgb_model.pkl
│   ├── scaler.pkl
│   └── label_encoder.pkl
│
├── utils/
│   ├── config.py             # Global constants
│   ├── paths.py              # File path helpers
│   └── pricing.py            # Crop market prices & profit calc
│
├── tests/
│   └── test_system.py        # pytest suite
│
├── .github/
│   └── workflows/ci.yml      # GitHub Actions CI
│
├── requirements.txt
└── README.md
```

---

## Features

### 🔬 Machine Learning
- **XGBoost Regressor** trained on soil + climate features
- Handles non-linear feature interactions
- Saved artifacts: model, scaler, label encoder

### 🧪 Feature Engineering
| Feature | Formula |
|---|---|
| Fertility Index | `(N + P + K) / 3` |
| Water Index | `rainfall × humidity / 100` |
| Soil Health | `pH × fertility_index` |
| Climate Stress | `\|temperature − 25\|` |

### 🌦️ Climate Risk (Monte Carlo)
Perturbs climate variables over N simulations:
```
temperature += Normal(0, 2)
rainfall    *= Uniform(0.8, 1.2)
humidity    *= Uniform(0.9, 1.1)
```
Risk score = `std(yields) / mean(yields)` (coefficient of variation)

### ⚡ NSGA-II Optimisation
Three simultaneous objectives:
1. **Maximise** yield
2. **Maximise** profit  `(yield × price) − fertiliser_cost`
3. **Minimise** climate risk score

User can select preference: `max_yield` | `max_profit` | `balanced`

---

## Quick Start

```bash
# 1. Clone
git clone https://github.com/your-username/crop_ai_system.git
cd crop_ai_system

# 2. Install
pip install -r requirements.txt

# 3. Add dataset (see Data section below)

# 4. Train
python -m training.train_model

# 5. Start backend
python -m backend.main

# 6. Start frontend (new terminal)
streamlit run frontend/app.py
```

Open **http://localhost:8501** in your browser.

---

## Step-by-Step Setup

### Prerequisites
- Python 3.11+
- pip

### 1 · Clone the repository
```bash
git clone https://github.com/your-username/crop_ai_system.git
cd crop_ai_system
```

### 2 · Create a virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows
```

### 3 · Install dependencies
```bash
pip install -r requirements.txt
```

### 4 · Add the dataset

Place `Crop_recommendation.csv` in the `data/` folder.
The CSV must contain columns: `N, P, K, temperature, humidity, ph, rainfall, label`

A widely-used public version is available on Kaggle:
[Crop Recommendation Dataset](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset)

If no `yield` column is present the training script will synthesise a realistic one automatically.

### 5 · Train the model
```bash
python -m training.train_model
```

Expected output:
```
[1/6] Loading dataset ...
[2/6] 'yield' column not found — synthesising target ...
[3/6] Engineering features ...
[4/6] Scaling features ...
[5/6] Training XGBoost regressor ...
      RMSE : 3.xxxx
      R²   : 0.9x
[6/6] Saving artifacts to models/ ...
      ✓  xgb_model.pkl
      ✓  scaler.pkl
      ✓  label_encoder.pkl
```

### 6 · Start the FastAPI backend
```bash
python -m backend.main
# or
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

Interactive API docs: **http://localhost:8000/docs**

### 7 · Start the Streamlit frontend
```bash
streamlit run frontend/app.py
```

Dashboard: **http://localhost:8501**

---

## API Reference

### `GET /`
Health check.

```json
{ "status": "ok", "message": "Crop AI Decision Support API is running." }
```

### `GET /crops`
List all known crop types.

```json
{ "crops": ["apple", "banana", "chickpea", ...] }
```

### `POST /predict`
Predict yield and climate risk.

**Request body:**
```json
{
  "N": 60, "P": 40, "K": 40,
  "temperature": 25, "humidity": 70,
  "ph": 6.5, "rainfall": 120,
  "crop": "rice",
  "n_simulations": 500
}
```

**Response:**
```json
{
  "yield": 42.73,
  "risk_score": 0.0821,
  "mean_yield": 41.95,
  "std_yield": 3.44,
  "percentile_5": 36.12,
  "percentile_95": 47.88
}
```

### `POST /optimize`
Run NSGA-II optimisation.

**Request body:**
```json
{
  "crop": "rice",
  "preference": "balanced",
  "pop_size": 50,
  "n_gen": 30,
  "n_sim": 30
}
```

**Response:**
```json
{
  "N": 87.4, "P": 62.1, "K": 45.8,
  "temperature": 24.6, "humidity": 78.3,
  "ph": 6.4, "rainfall": 145.2,
  "yield": 51.23,
  "profit": 153.81,
  "risk_score": 0.062,
  "pareto_size": 47
}
```

---

## Running Tests

```bash
# Make sure models are trained first
pytest tests/ -v
```

Test coverage includes:
- Feature engineering functions
- Model loading
- Single-point yield prediction
- Monte Carlo simulation statistics
- FastAPI endpoint responses

---

## Configuration

Edit `utils/config.py` to tune global settings:

```python
N_SIMULATIONS   = 500    # Monte Carlo scenarios per prediction
NSGA2_POP_SIZE  = 100    # NSGA-II population size
NSGA2_N_GEN     = 50     # NSGA-II generations
OPTIMAL_TEMP    = 25.0   # Reference temperature for climate stress (°C)
API_HOST        = "0.0.0.0"
API_PORT        = 8000
BACKEND_URL     = "http://localhost:8000"
```

Edit `utils/pricing.py` to update crop market prices and fertiliser costs.

---

## Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/my-feature`
3. Commit changes: `git commit -m "Add my feature"`
4. Push: `git push origin feature/my-feature`
5. Open a Pull Request

Please run `pytest tests/` before submitting.

---

## Future Improvements

- 🛰️ Satellite weather data integration
- 📊 Real crop yield datasets (FAO / USDA)
- 🤖 Transformer models for weather sequence modelling
- 🔄 Reinforcement learning for crop rotation planning
- 🗺️ Geospatial soil data integration (PostGIS / QGIS)

---

## License

MIT License — see [LICENSE](LICENSE) for details.
