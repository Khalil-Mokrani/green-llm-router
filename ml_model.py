# Owner: Person 2
# Loads the trained models once, then predicts instantly.
import os
import joblib
import numpy as np

_DIR = os.path.dirname(os.path.abspath(__file__))
_CONSUMPTION = joblib.load(os.path.join(_DIR, "consumption.joblib"))  # {"energy_wh": model, ...}
_STRENGTH = joblib.load(os.path.join(_DIR, "strength.joblib"))        # {"model", "min", "max"}

def predict_consumption(strength: float, query_length: int) -> dict:
    """Expected energy / carbon / water for a model of this strength (same features as train_models.py)."""
    X = np.array([[float(strength), np.log(float(query_length))]])
    return {k: float(np.exp(m.predict(X)[0])) for k, m in _CONSUMPTION.items()}

def predict_strength(energy_wh: float, query_length: int) -> float:
    """Best strength achievable at this energy (90th percentile), kept inside the observed range."""
    X = np.array([[np.log(max(float(energy_wh), 1e-6)), np.log(float(query_length))]])
    p = float(_STRENGTH["model"].predict(X)[0])
    return float(np.clip(p, _STRENGTH["min"], _STRENGTH["max"]))
