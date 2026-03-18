# utils/paths.py
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODELS_DIR   = os.path.join(BASE_DIR, "models")
DATA_DIR     = os.path.join(BASE_DIR, "data")

MODEL_PATH   = os.path.join(MODELS_DIR, "xgb_model.pkl")
SCALER_PATH  = os.path.join(MODELS_DIR, "scaler.pkl")
ENCODER_PATH = os.path.join(MODELS_DIR, "label_encoder.pkl")
DATA_PATH    = os.path.join(DATA_DIR,   "Crop_recommendation.csv")
