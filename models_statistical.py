"""
models_statistical.py — Statistical forecasting models.

Each model has a consistent interface:
    fit_predict(series, horizon, seasonal_period) -> np.array of length `horizon`

Models implemented:
    1. Seasonal Naïve — repeats last seasonal cycle
    2. ETS (Exponential Smoothing / Holt-Winters) — via statsmodels
    3. Auto ARIMA — via statsforecast
    4. Theta — via statsforecast
"""

import numpy as np
import warnings

warnings.filterwarnings("ignore")

# AutoARIMA/Theta become extremely slow with large seasonal periods (e.g. 52).
# Cap at 24 for these models; ETS handles larger periods better.
MAX_ARIMA_SEASON = 24


# ---------------------------------------------------------------------------
# 1. Seasonal Naïve
# ---------------------------------------------------------------------------
def seasonal_naive(series, horizon, seasonal_period):
    """
    Repeat the last seasonal cycle as the forecast.

    For non-seasonal data (period=1), this is equivalent to the naïve method
    (repeat the last value).
    """
    series = np.asarray(series, dtype=float)
    sp = max(1, seasonal_period)

    forecast = np.zeros(horizon)
    for i in range(horizon):
        # Look back by one full season
        idx = len(series) - sp + (i % sp)
        if idx >= 0:
            forecast[i] = series[idx]
        else:
            forecast[i] = series[0]

    return forecast


# ---------------------------------------------------------------------------
# 2. Exponential Smoothing (ETS / Holt-Winters)
# ---------------------------------------------------------------------------
def ets(series, horizon, seasonal_period):
    """
    Exponential Smoothing using statsmodels.

    Automatically selects additive/multiplicative trend and seasonality
    based on the data characteristics.
    """
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    series = np.asarray(series, dtype=float)
    sp = max(1, seasonal_period)

    # Need at least 2 full seasonal cycles for seasonal ETS
    use_seasonal = sp > 1 and len(series) >= 2 * sp

    best_forecast = None
    best_aic = np.inf

    configs = []
    if use_seasonal:
        # Try different combinations
        for trend in ["add", "mul", None]:
            for seasonal_type in ["add", "mul"]:
                configs.append((trend, seasonal_type, sp))
    else:
        # Non-seasonal
        for trend in ["add", "mul", None]:
            configs.append((trend, None, None))

    for trend, seasonal_type, period in configs:
        try:
            model = ExponentialSmoothing(
                series,
                trend=trend,
                seasonal=seasonal_type,
                seasonal_periods=period,
                initialization_method="estimated",
            )
            fit = model.fit(disp=False, optimized=True)

            if fit.aic < best_aic:
                best_aic = fit.aic
                best_forecast = fit.forecast(horizon)
        except Exception:
            continue

    if best_forecast is None:
        # Fallback to seasonal naive
        return seasonal_naive(series, horizon, sp)

    result = np.asarray(best_forecast, dtype=float)

    # If ETS produces a constant forecast, use drift method instead
    if np.std(result) == 0 and len(series) > 1:
        # Drift = last value + average change per step * steps ahead
        drift = (series[-1] - series[0]) / (len(series) - 1)
        result = np.array([series[-1] + drift * (i + 1) for i in range(horizon)])

    return result


# ---------------------------------------------------------------------------
# 3. Auto ARIMA (via statsforecast)
# ---------------------------------------------------------------------------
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
# 4. Theta Method (via statsforecast)
# ---------------------------------------------------------------------------
def theta(series, horizon, seasonal_period):
    """
    Theta method using statsforecast's Theta implementation.

    The Theta method was the surprise winner of the M3 competition.
    """
    from statsforecast import StatsForecast
    from statsforecast.models import Theta as ThetaModel
    import pandas as pd

    series = np.asarray(series, dtype=float)
    sp = max(1, seasonal_period)

    # Cap seasonal period to avoid extremely slow Theta fitting
    if sp > MAX_ARIMA_SEASON:
        sp = 1  # treat as non-seasonal for Theta

    n = len(series)
    df = pd.DataFrame({
        "unique_id": ["ts"] * n,
        "ds": pd.RangeIndex(n),
        "y": series,
    })

    model = StatsForecast(
        models=[ThetaModel(season_length=sp)],
        freq=1,
        n_jobs=1,
    )
    model.fit(df)
    forecast_df = model.predict(h=horizon)

    return forecast_df["Theta"].values.astype(float)


# ---------------------------------------------------------------------------
# Registry of all statistical models
# ---------------------------------------------------------------------------
STATISTICAL_MODELS = {
    "SeasonalNaive": seasonal_naive,
    "ETS": ets,
    "AutoARIMA": auto_arima,
    "Theta": theta,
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
