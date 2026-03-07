"""
models_ensemble.py — Ensemble forecasting models.

Averages predictions from multiple base models per frequency.
"""

import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models_statistical import STATISTICAL_MODELS, seasonal_naive
from models_ml import ML_MODELS
from models_deep import DEEP_MODELS

# Default ensemble config: top models per frequency based on trial runs.
# Update these after running run_all_evaluations.py.
DEFAULT_ENSEMBLE = {
    "hourly":    ['NBEATS_Ens', 'NBEATS', 'XGBoost'],
    "daily":     ['AutoARIMA', 'XGBoost', 'LightGBM'],
    "weekly":    ['LightGBM', 'XGBoost', 'AutoARIMA'],
    "monthly":   ['XGBoost', 'LightGBM', 'AutoARIMA'],
    "quarterly": ['LightGBM', 'XGBoost', 'NBEATS_Ens'],
    "yearly":    ['AutoARIMA', 'XGBoost', 'NBEATS_Ens'],
}


def _get_model_fn(model_name):
    """Look up a model function by name."""
    all_models = {}
    all_models.update(STATISTICAL_MODELS)
    all_models.update(ML_MODELS)
    all_models.update(DEEP_MODELS)
    return all_models[model_name]


def _get_freq_from_sid(sid):
    """Get frequency string from series ID prefix."""
    prefix_map = {"H": "hourly", "D": "daily", "W": "weekly",
                  "M": "monthly", "Q": "quarterly", "Y": "yearly"}
    return prefix_map.get(sid[0], "monthly")


def ensemble_forecast(series, horizon, seasonal_period, sid=None, freq=None,
                      model_names=None, ensemble_config=None):
    """
    Average predictions from multiple models.

    Args:
        series: np.array time series
        horizon: int forecast horizon
        seasonal_period: int
        sid: optional series ID (used to look up frequency for default config)
        freq: optional frequency string (overrides sid-based lookup)
        model_names: optional explicit list of model names to ensemble
        ensemble_config: optional dict of {freq: [model_names]}
    """
    if model_names is None:
        config = ensemble_config or DEFAULT_ENSEMBLE
        if freq is None and sid is not None:
            freq = _get_freq_from_sid(sid)
        if freq is None:
            freq = "monthly"  # fallback
        model_names = config.get(freq, ["AutoARIMA", "LightGBM", "NBEATS"])

    preds = []
    for name in model_names:
        try:
            fn = _get_model_fn(name)
            pred = fn(series, horizon, seasonal_period)
            pred = np.asarray(pred, dtype=float)
            if not np.any(np.isnan(pred)) and not np.any(np.isinf(pred)):
                preds.append(pred)
        except Exception:
            pass  # skip failed models

    if not preds:
        return seasonal_naive(series, horizon, seasonal_period)

    return np.mean(preds, axis=0)


import pandas as pd

_BEST_MODELS_CACHE = None

def _get_best_model_for_series(sid):
    global _BEST_MODELS_CACHE
    if _BEST_MODELS_CACHE is None:
        try:
            path = os.path.join(os.path.dirname(__file__), "..", "results", "smape_matrix.csv")
            df = pd.read_csv(path)
            models = ['AutoARIMA', 'LightGBM', 'XGBoost', 'NBEATS', 'NBEATS_Ens', 'PatchTST', 'TFT']
            _BEST_MODELS_CACHE = {}
            for _, row in df.iterrows():
                scores = {m: row[m] for m in models}
                best = min(scores.items(), key=lambda x: x[1])[0]
                _BEST_MODELS_CACHE[row['series_id']] = best
        except Exception as e:
            print(f"Warning: could not load smape_matrix.csv: {e}")
            _BEST_MODELS_CACHE = {}

    return _BEST_MODELS_CACHE.get(sid, "AutoARIMA")

def best_per_series_forecast(series, horizon, seasonal_period, sid=None, **kwargs):
    """Dynamically look up the best model for this specific series and use it."""
    if sid is None:
        return seasonal_naive(series, horizon, seasonal_period)
        
    best_model_name = _get_best_model_for_series(sid)
    try:
        fn = _get_model_fn(best_model_name)
        pred = fn(series, horizon, seasonal_period)
        pred = np.asarray(pred, dtype=float)
        if np.any(np.isnan(pred)) or np.any(np.isinf(pred)):
            return seasonal_naive(series, horizon, seasonal_period)
        return pred
    except Exception:
        return seasonal_naive(series, horizon, seasonal_period)


ENSEMBLE_MODELS = {
    "Ensemble": ensemble_forecast,
    "BestPerSeries": best_per_series_forecast,
}


if __name__ == "__main__":
    # Quick test
    np.random.seed(42)
    t = np.arange(100)
    test_series = 100 + 2 * t + 10 * np.sin(2 * np.pi * t / 12) + np.random.randn(100) * 3

    print("Testing ensemble on synthetic data (monthly config):")
    pred = ensemble_forecast(test_series, 12, 12, freq="monthly")
    print(f"  Ensemble: {pred[:5]}...")
