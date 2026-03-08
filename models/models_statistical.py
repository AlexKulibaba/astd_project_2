"""
models_statistical.py — Statistical forecasting models.

Each model has a consistent interface:
    fit_predict(series, horizon, seasonal_period) -> np.array of length `horizon`

Models implemented:
    1. Auto ARIMA — via statsforecast (baseline)
"""

import numpy as np
import warnings

warnings.filterwarnings("ignore")

# AutoARIMA becomes extremely slow with large seasonal periods (e.g. 52).
# Cap at 24 for this model.
MAX_ARIMA_SEASON = 24


def seasonal_naive(series, horizon, seasonal_period):
    """
    Repeat the last seasonal cycle as the forecast.
    Used internally as a fallback when other models fail.
    """
    series = np.asarray(series, dtype=float)
    sp = max(1, seasonal_period)

    forecast = np.zeros(horizon)
    for i in range(horizon):
        idx = len(series) - sp + (i % sp)
        if idx >= 0:
            forecast[i] = series[idx]
        else:
            forecast[i] = series[0]

    return forecast


def auto_arima(series, horizon, seasonal_period):
    """
    Automatic ARIMA model selection using statsforecast's AutoARIMA.
    """
    from statsforecast import StatsForecast
    from statsforecast.models import AutoARIMA
    import pandas as pd

    series = np.asarray(series, dtype=float)
    sp = max(1, seasonal_period)

    # Cap seasonal period to avoid extremely slow ARIMA fitting
    if sp > MAX_ARIMA_SEASON:
        sp = 1  # treat as non-seasonal for ARIMA

    # statsforecast expects a DataFrame with columns: unique_id, ds, y
    n = len(series)
    df = pd.DataFrame({
        "unique_id": ["ts"] * n,
        "ds": pd.RangeIndex(n),
        "y": series,
    })

    model = StatsForecast(
        models=[AutoARIMA(season_length=sp)],
        freq=1,
        n_jobs=1,
    )
    model.fit(df)
    forecast_df = model.predict(h=horizon)

    return forecast_df["AutoARIMA"].values.astype(float)


# ---------------------------------------------------------------------------
# Registry of statistical models
# ---------------------------------------------------------------------------

# TODO: add more versions of auto arima and run eval
STATISTICAL_MODELS = {
    "AutoARIMA_24": auto_arima,
    "AutoARIMA_12": auto_arima,
}


if __name__ == "__main__":
    # Quick test with synthetic seasonal data
    np.random.seed(42)
    t = np.arange(100)
    test_series = 100 + 2 * t + 10 * np.sin(2 * np.pi * t / 12) + np.random.randn(100) * 3

    horizon = 12
    sp = 12

    print("Testing statistical models on synthetic data:")
    print(f"  Series length: {len(test_series)}, horizon: {horizon}, sp: {sp}")
    print()

    for name, model_fn in STATISTICAL_MODELS.items():
        try:
            pred = model_fn(test_series, horizon, sp)
            print(f"  {name:15s}: {pred[:5]}...")
        except Exception as e:
            print(f"  {name:15s}: FAILED — {e}")
