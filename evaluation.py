"""
evaluation.py — sMAPE metric and time series cross-validation.

Implements the exact competition metric and rolling-origin CV
for fair model comparison.
"""

import numpy as np


def smape(actual, predicted):
    """
    Symmetric Mean Absolute Percentage Error (sMAPE).

    sMAPE = (2/h) * Σ |Y_t - Ŷ_t| / (|Y_t| + |Ŷ_t|) * 100%

    Args:
        actual: np.array of true values
        predicted: np.array of predicted values

    Returns:
        float: sMAPE in percentage (0-200)
    """
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    denominator = np.abs(actual) + np.abs(predicted)
    # Avoid division by zero: if both actual and predicted are 0, error is 0
    mask = denominator > 0
    if not mask.any():
        return 0.0

    result = np.zeros_like(actual)
    result[mask] = np.abs(actual[mask] - predicted[mask]) / denominator[mask]

    return float(np.mean(result) * 200)


def time_series_cv(series, model_fn, horizon, seasonal_period, n_splits=3):
    """
    Rolling-origin time series cross-validation.

    Splits the series into train/test by holding out the last `horizon`
    observations, then shifting backwards. Returns mean sMAPE across folds.

    Args:
        series: np.array of the full time series
        model_fn: callable(train_series, horizon, seasonal_period) -> np.array
        horizon: int, forecasting horizon
        seasonal_period: int, seasonal period
        n_splits: int, number of CV folds

    Returns:
        float: mean sMAPE across all folds
    """
    n = len(series)

    # Need at least 2*horizon + seasonal_period for meaningful CV
    min_train = max(2 * seasonal_period, horizon + seasonal_period)

    scores = []
    for i in range(n_splits):
        # Test set ends at n - i*horizon
        test_end = n - i * horizon
        test_start = test_end - horizon

        if test_start < min_train:
            break  # Not enough training data for more folds

        train = series[:test_start]
        test = series[test_start:test_end]

        try:
            pred = model_fn(train, horizon, seasonal_period)
            pred = np.asarray(pred, dtype=float)

            # Clip to same length in case model returns different length
            h = min(len(test), len(pred))
            score = smape(test[:h], pred[:h])
            scores.append(score)
        except Exception as e:
            # Model failed on this fold — penalize with high sMAPE
            scores.append(200.0)

    if not scores:
        return 200.0  # Could not evaluate at all

    return float(np.mean(scores))


if __name__ == "__main__":
    # Quick test
    actual = np.array([100, 110, 120, 130, 140])
    predicted = np.array([105, 108, 125, 128, 145])
    print(f"sMAPE example: {smape(actual, predicted):.2f}%")

    # Test with perfect predictions
    print(f"sMAPE (perfect): {smape(actual, actual):.2f}%")

    # Test with zeros
    print(f"sMAPE (vs zeros): {smape(actual, np.zeros(5)):.2f}%")
