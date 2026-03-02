"""
main.py — Orchestrator for the time series forecasting competition.

Runs all models on all 60 series, evaluates with cross-validation,
selects the best models, and generates submission CSVs.

Usage:
    python3 main.py          # full pipeline
    python3 main.py --quick  # skip CV, use all models (fast test)
"""

import sys
import time
import numpy as np
import pandas as pd

from data_loader import (
    load_all_series, load_tsinfo, SEASONAL_PERIODS, HORIZONS, FREQUENCIES
)
from evaluation import smape, time_series_cv
from models_statistical import STATISTICAL_MODELS
from models_ml import ML_MODELS
from models_ensemble import ensemble_top_n, ensemble_weighted
from generate_submissions import generate_submission_csvs, validate_submissions


def get_all_models():
    """Return combined dict of all individual models."""
    all_models = {}
    all_models.update(STATISTICAL_MODELS)
    all_models.update(ML_MODELS)
    return all_models


def run_cross_validation(all_data, tsinfo):
    """
    Run time series CV for every model on every series.

    Returns:
        cv_scores: dict of {series_id: {model_name: sMAPE}}
    """
    all_models = get_all_models()
    cv_scores = {}

    for freq in FREQUENCIES:
        series_dict = all_data[freq]
        horizon = HORIZONS[freq]
        sp = SEASONAL_PERIODS[freq]

        print(f"\n{'='*60}")
        print(f"Cross-validating {freq.upper()} series (horizon={horizon}, sp={sp})")
        print(f"{'='*60}")

        for sid, series in series_dict.items():
            cv_scores[sid] = {}
            print(f"\n  {sid} (length={len(series)}):")

            for model_name, model_fn in all_models.items():
                t0 = time.time()
                score = time_series_cv(
                    series, model_fn, horizon, sp, n_splits=3
                )
                elapsed = time.time() - t0
                cv_scores[sid][model_name] = score
                print(f"    {model_name:15s}: sMAPE={score:7.2f}%  ({elapsed:.1f}s)")

    return cv_scores


def print_summary_table(cv_scores):
    """Print a summary table of mean sMAPE per model per frequency."""
    all_models = get_all_models()
    model_names = list(all_models.keys())

    # Group by frequency
    freq_prefix = {"H": "Hourly", "D": "Daily", "W": "Weekly",
                   "M": "Monthly", "Q": "Quarterly", "Y": "Yearly"}

    print(f"\n{'='*80}")
    print("SUMMARY: Mean sMAPE by Frequency and Model")
    print(f"{'='*80}")

    header = f"{'Frequency':12s}" + "".join(f"{m:>15s}" for m in model_names)
    print(header)
    print("-" * len(header))

    overall = {m: [] for m in model_names}

    for prefix, freq_name in freq_prefix.items():
        freq_series = {sid: scores for sid, scores in cv_scores.items()
                       if sid.startswith(prefix)}
        if not freq_series:
            continue

        row = f"{freq_name:12s}"
        for model_name in model_names:
            scores = [cv_scores[sid][model_name] for sid in freq_series]
            mean_score = np.mean(scores)
            overall[model_name].extend(scores)
            row += f"{mean_score:15.2f}"
        print(row)

    print("-" * len(header))
    row = f"{'OVERALL':12s}"
    for model_name in model_names:
        mean_score = np.mean(overall[model_name])
        row += f"{mean_score:15.2f}"
    print(row)
    print()


def generate_predictions(all_data, cv_scores=None):
    """
    Generate final predictions for all series using all models.

    Returns:
        all_predictions: dict of {model_name: {series_id: np.array}}
    """
    all_models = get_all_models()
    all_predictions = {name: {} for name in all_models}

    for freq in FREQUENCIES:
        series_dict = all_data[freq]
        horizon = HORIZONS[freq]
        sp = SEASONAL_PERIODS[freq]

        print(f"\n  Generating {freq} predictions...")

        for sid, series in series_dict.items():
            for model_name, model_fn in all_models.items():
                try:
                    pred = model_fn(series, horizon, sp)
                    pred = np.asarray(pred, dtype=float)

                    # Safety: replace NaN/Inf with seasonal naive fallback
                    if np.any(np.isnan(pred)) or np.any(np.isinf(pred)):
                        from models_statistical import seasonal_naive
                        pred = seasonal_naive(series, horizon, sp)

                    # Ensure correct length
                    if len(pred) != horizon:
                        pred = pred[:horizon] if len(pred) > horizon else \
                            np.pad(pred, (0, horizon - len(pred)),
                                   constant_values=pred[-1])

                    all_predictions[model_name][sid] = pred
                except Exception as e:
                    print(f"    WARNING: {model_name} failed on {sid}: {e}")
                    # Fallback to seasonal naive
                    from models_statistical import seasonal_naive
                    all_predictions[model_name][sid] = seasonal_naive(
                        series, horizon, sp
                    )

    return all_predictions


def select_best_per_series(all_predictions, cv_scores):
    """
    Submission 1: For each series, pick the model with lowest CV sMAPE.

    Returns:
        dict of {series_id: np.array}
    """
    best_predictions = {}

    for sid in cv_scores:
        scores = cv_scores[sid]
        best_model = min(scores, key=scores.get)
        best_predictions[sid] = all_predictions[best_model][sid]

    return best_predictions


def select_ensemble_per_series(all_predictions, cv_scores):
    """
    Submission 2: For each series, ensemble the top-2 models.

    Returns:
        dict of {series_id: np.array}
    """
    ensemble_predictions = {}

    for sid in cv_scores:
        sid_preds = {m: all_predictions[m][sid] for m in all_predictions
                     if sid in all_predictions[m]}
        sid_scores = cv_scores[sid]

        ensemble_predictions[sid] = ensemble_top_n(sid_preds, sid_scores, n=2)

    return ensemble_predictions


def main():
    quick_mode = "--quick" in sys.argv

    print("=" * 60)
    print("TIME SERIES FORECASTING COMPETITION PIPELINE")
    print("=" * 60)

    # 1. Load data
    print("\n[1/5] Loading data...")
    all_data = load_all_series()
    tsinfo = load_tsinfo()
    total_series = sum(len(v) for v in all_data.values())
    print(f"  Loaded {total_series} series across {len(FREQUENCIES)} frequencies")

    # 2. Cross-validation (skip in quick mode)
    cv_scores = None
    if not quick_mode:
        print("\n[2/5] Running cross-validation...")
        cv_scores = run_cross_validation(all_data, tsinfo)
        print_summary_table(cv_scores)
    else:
        print("\n[2/5] Skipping CV (quick mode)")

    # 3. Generate predictions with all models
    print("\n[3/5] Generating final predictions...")
    all_predictions = generate_predictions(all_data, cv_scores)

    # 4. Select submissions
    print("\n[4/5] Selecting submissions...")

    if cv_scores:
        # Submission 1: best model per series
        sub1 = select_best_per_series(all_predictions, cv_scores)
        # Submission 2: top-2 ensemble per series
        sub2 = select_ensemble_per_series(all_predictions, cv_scores)

        # Print which models were selected for submission 1
        model_counts = {}
        for sid in cv_scores:
            best = min(cv_scores[sid], key=cv_scores[sid].get)
            model_counts[best] = model_counts.get(best, 0) + 1
        print("\n  Submission 1 — Best model selection:")
        for model, count in sorted(model_counts.items(), key=lambda x: -x[1]):
            print(f"    {model}: selected for {count} series")
    else:
        # Quick mode: use Theta for sub1, ETS for sub2
        sub1 = all_predictions.get("Theta", all_predictions.get("ETS", {}))
        sub2 = all_predictions.get("ETS", all_predictions.get("AutoARIMA", {}))
        print("  Quick mode: using Theta (sub1) and ETS (sub2)")

    # 5. Generate submission CSVs
    print("\n[5/5] Generating submission files...")
    print("\n  Submission 1 (best per series):")
    generate_submission_csvs(sub1, model_number=1)
    print("\n  Submission 2 (top-2 ensemble):")
    generate_submission_csvs(sub2, model_number=2)

    # Validate
    print("\n" + "=" * 60)
    print("VALIDATION")
    print("=" * 60)
    all_valid = validate_submissions()

    if all_valid:
        print("\n✓ All submission files are valid and ready!")
    else:
        print("\n✗ Some issues found — please check above.")

    print("\nDone!")


if __name__ == "__main__":
    main()
