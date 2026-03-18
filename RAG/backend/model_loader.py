# backend/model_loader.py
"""Singleton loader for trained model artifacts."""
import joblib
import sys, os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.paths import MODEL_PATH, SCALER_PATH, ENCODER_PATH


class ModelArtifacts:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._load()
        return cls._instance

    def _load(self):
        self.model   = joblib.load(MODEL_PATH)
        self.scaler  = joblib.load(SCALER_PATH)
        self.encoder = joblib.load(ENCODER_PATH)

    @property
    def classes(self):
        return list(self.encoder.classes_)


def get_artifacts() -> ModelArtifacts:
    return ModelArtifacts()
