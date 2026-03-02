"""
models_ensemble.py — Ensemble forecasting methods.

Combines predictions from multiple models to reduce forecast error.
Averaging forecasts from diverse models is a well-known technique
that often outperforms individual models.
"""

import numpy as np


def ensemble_average(predictions_dict):
    """
    Simple average ensemble of multiple model predictions.

    Args:
        predictions_dict: dict of {model_name: np.array of predictions}

    Returns:
        np.array: averaged predictions
    """
    if not predictions_dict:
        raise ValueError("No predictions to ensemble")

    preds = list(predictions_dict.values())
    return np.mean(preds, axis=0)


def ensemble_top_n(predictions_dict, scores_dict, n=2):
    """
    Ensemble the top-N models by sMAPE score (lower is better).

    Args:
        predictions_dict: dict of {model_name: np.array}
        scores_dict: dict of {model_name: float sMAPE score}
        n: number of top models to average

    Returns:
        np.array: averaged predictions from top-N models
    """
    if not predictions_dict or not scores_dict:
        raise ValueError("No predictions or scores to ensemble")

    # Sort models by sMAPE (ascending = best first)
    sorted_models = sorted(scores_dict.keys(), key=lambda m: scores_dict[m])
    top_models = sorted_models[:n]

    top_preds = [predictions_dict[m] for m in top_models if m in predictions_dict]

    if not top_preds:
        return ensemble_average(predictions_dict)

    return np.mean(top_preds, axis=0)


def ensemble_weighted(predictions_dict, scores_dict):
    """
    Weighted ensemble where weights are inversely proportional to sMAPE.

    Models with lower sMAPE get higher weight.

    Args:
        predictions_dict: dict of {model_name: np.array}
        scores_dict: dict of {model_name: float sMAPE score}

    Returns:
        np.array: weighted averaged predictions
    """
    if not predictions_dict or not scores_dict:
        raise ValueError("No predictions or scores to ensemble")

    models = [m for m in predictions_dict if m in scores_dict]
    if not models:
        return ensemble_average(predictions_dict)

    # Inverse sMAPE weights (add small epsilon to avoid div by zero)
    eps = 0.01
    weights = np.array([1.0 / (scores_dict[m] + eps) for m in models])
    weights = weights / weights.sum()

    preds = np.array([predictions_dict[m] for m in models])
    return np.average(preds, axis=0, weights=weights)


if __name__ == "__main__":
    # Quick test
    preds = {
        "ModelA": np.array([100, 110, 120]),
        "ModelB": np.array([102, 108, 122]),
        "ModelC": np.array([98, 112, 118]),
    }
    scores = {"ModelA": 5.0, "ModelB": 3.0, "ModelC": 8.0}

    print("Average ensemble:", ensemble_average(preds))
    print("Top-2 ensemble:", ensemble_top_n(preds, scores, n=2))
    print("Weighted ensemble:", ensemble_weighted(preds, scores))
