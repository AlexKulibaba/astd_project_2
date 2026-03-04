"""
models_ml.py — Machine Learning forecasting models (LightGBM, XGBoost).

Uses lag and rolling-window features for recursive multi-step forecasting.
"""

import numpy as np
import warnings

warnings.filterwarnings("ignore")


def _create_features(series, seasonal_period, n_lags=None):
    """
    Create supervised learning features from a time series.

    Features include:
        - Lag values (1, 2, ..., n_lags)
        - Rolling mean (window = seasonal_period)
        - Rolling std (window = seasonal_period)
        - Lag at seasonal period (same point last season)

    Returns:
        X: np.array of shape (n_samples, n_features)
        y: np.array of shape (n_samples,)
    """
    sp = max(1, seasonal_period)
    if n_lags is None:
        n_lags = max(sp * 2, 14)  # At least 2 seasons of lags

    n = len(series)
    start = max(n_lags, sp + 1)  # need enough history

    if start >= n:
        start = n_lags

    X_rows = []
    y_vals = []

    for i in range(start, n):
        features = []

        # Lag features
        for lag in range(1, n_lags + 1):
            if i - lag >= 0:
                features.append(series[i - lag])
            else:
                features.append(0.0)

        # Rolling mean over one season
        window_start = max(0, i - sp)
        features.append(np.mean(series[window_start:i]))

        # Rolling std over one season
        if i - window_start > 1:
            features.append(np.std(series[window_start:i]))
        else:
            features.append(0.0)

        # Seasonal lag (value at same point last season)
        if i - sp >= 0:
            features.append(series[i - sp])
        else:
            features.append(series[0])

        X_rows.append(features)
        y_vals.append(series[i])

    return np.array(X_rows), np.array(y_vals)


def _create_prediction_features(series, seasonal_period, n_lags, current_preds):
    """Create features for the next step in recursive prediction."""
    sp = max(1, seasonal_period)

    # Combine original series + predictions so far
    extended = np.concatenate([series, current_preds])
    i = len(extended)

    features = []

    # Lag features
    for lag in range(1, n_lags + 1):
        if i - lag >= 0:
            features.append(extended[i - lag])
        else:
            features.append(0.0)

    # Rolling mean
    window_start = max(0, i - sp)
    features.append(np.mean(extended[window_start:i]))

    # Rolling std
    if i - window_start > 1:
        features.append(np.std(extended[window_start:i]))
    else:
        features.append(0.0)

    # Seasonal lag
    if i - sp >= 0:
        features.append(extended[i - sp])
    else:
        features.append(extended[0])

    return np.array(features).reshape(1, -1)


# ---------------------------------------------------------------------------
# LightGBM
# ---------------------------------------------------------------------------
def lightgbm_forecast(series, horizon, seasonal_period):
    """
    LightGBM-based recursive multi-step forecasting.

    1. Creates lag/rolling features from the training series.
    2. Trains a LightGBM regressor.
    3. Recursively predicts one step at a time for `horizon` steps.
    """
    import lightgbm as lgb

    series = np.asarray(series, dtype=float)
    sp = max(1, seasonal_period)
    n_lags = max(sp * 2, 14)

    # Create training features
    X_train, y_train = _create_features(series, sp, n_lags)

    if len(X_train) < 10:
        # Not enough data for ML — fallback to last value
        return np.full(horizon, series[-1])

    # Train LightGBM
    model = lgb.LGBMRegressor(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=max(3, len(X_train) // 20),
        subsample=0.8,
        colsample_bytree=0.8,
        verbose=-1,
        random_state=42,
    )
    model.fit(X_train, y_train)

    # Recursive multi-step prediction
    predictions = []
    for step in range(horizon):
        X_pred = _create_prediction_features(
            series, sp, n_lags, np.array(predictions)
        )
        pred = model.predict(X_pred)[0]
        predictions.append(pred)

    return np.array(predictions)


# ---------------------------------------------------------------------------
# XGBoost
# ---------------------------------------------------------------------------
def xgboost_forecast(series, horizon, seasonal_period):
    """
    XGBoost-based recursive multi-step forecasting.

    Same feature engineering as LightGBM but uses XGBoost as the learner.
    """
    from xgboost import XGBRegressor

    series = np.asarray(series, dtype=float)
    sp = max(1, seasonal_period)
    n_lags = max(sp * 2, 14)

    # Create training features
    X_train, y_train = _create_features(series, sp, n_lags)

    if len(X_train) < 10:
        return np.full(horizon, series[-1])

    # Train XGBoost
    model = XGBRegressor(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        verbosity=0,
        random_state=42,
    )
    model.fit(X_train, y_train)

    # Recursive multi-step prediction
    predictions = []
    for step in range(horizon):
        X_pred = _create_prediction_features(
            series, sp, n_lags, np.array(predictions)
        )
        pred = model.predict(X_pred)[0]
        predictions.append(pred)

    return np.array(predictions)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
ML_MODELS = {
    "LightGBM": lightgbm_forecast,
    "XGBoost": xgboost_forecast,
}


if __name__ == "__main__":
    # Quick test
    np.random.seed(42)
    t = np.arange(100)
    test_series = 100 + 2 * t + 10 * np.sin(2 * np.pi * t / 12) + np.random.randn(100) * 3

    horizon = 12
    sp = 12

    print("Testing ML models on synthetic data:")
    for name, model_fn in ML_MODELS.items():
        try:
            pred = model_fn(test_series, horizon, sp)
            print(f"  {name:15s}: {pred[:5]}...")
        except Exception as e:
            print(f"  {name:15s}: FAILED — {e}")
