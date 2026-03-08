"""
predict.py — Pick two models and generate submission CSVs.

Usage:
    python3 predict.py                                    # interactive mode
    python3 predict.py --model1 AutoARIMA --model2 XGBoost  # non-interactive

Available models: AutoARIMA, LightGBM, XGBoost, NBEATS, PatchTST, TFT
"""

import time
import argparse
import sys
import os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "models"))

from data_loader import load_all_series, load_tsinfo, SEASONAL_PERIODS, HORIZONS, FREQUENCIES
from models_statistical import STATISTICAL_MODELS, seasonal_naive
from models_ml import ML_MODELS
from models_deep import DEEP_MODELS
from models_ensemble import ENSEMBLE_MODELS
from generate_submissions import generate_submission_csvs, validate_submissions


def get_all_models():
    """Return combined dict of all individual models."""
    all_models = {}
    all_models.update(STATISTICAL_MODELS)
    all_models.update(ML_MODELS)
    all_models.update(DEEP_MODELS)
    all_models.update(ENSEMBLE_MODELS)
    return all_models


def pick_model_interactive(all_models, label):
    """Prompt the user to pick a model by number."""
    model_names = list(all_models.keys())
    print(f"\nSelect {label}:")
    for i, name in enumerate(model_names, 1):
        print(f"  {i}. {name}")

    while True:
        try:
            choice = int(input(f"\nEnter number (1-{len(model_names)}): "))
            if 1 <= choice <= len(model_names):
                return model_names[choice - 1]
        except (ValueError, EOFError):
            pass
        print("Invalid choice, try again.")


def generate_predictions_single_model(model_name, model_fn, all_data):
    """Run a single model on all series and return predictions dict."""
    predictions = {}

    for freq in FREQUENCIES:
        series_dict = all_data[freq]
        horizon = HORIZONS[freq]
        sp = SEASONAL_PERIODS[freq]

        for sid, series in series_dict.items():
            t0 = time.time()
            try:
                # Pass sid for models that use it (e.g. Ensemble)
                try:
                    pred = model_fn(series, horizon, sp, sid=sid)
                except TypeError:
                    pred = model_fn(series, horizon, sp)
                pred = np.asarray(pred, dtype=float)

                # Safety: replace NaN/Inf with seasonal naive fallback
                if np.any(np.isnan(pred)) or np.any(np.isinf(pred)):
                    pred = seasonal_naive(series, horizon, sp)

                # Ensure correct length
                if len(pred) != horizon:
                    pred = pred[:horizon] if len(pred) > horizon else \
                        np.pad(pred, (0, horizon - len(pred)),
                               constant_values=pred[-1])

                predictions[sid] = pred
                elapsed = time.time() - t0
                print(f"    {sid}: OK ({elapsed:.1f}s)")

            except Exception as e:
                print(f"    {sid}: FAILED ({e}), using seasonal naive fallback")
                predictions[sid] = seasonal_naive(series, horizon, sp)

    return predictions


def main():
    parser = argparse.ArgumentParser(description="Generate submission CSVs with two selected models.")
    parser.add_argument("--model1", type=str, help="Name of model for submission 1")
    parser.add_argument("--model2", type=str, help="Name of model for submission 2")
    args = parser.parse_args()

    all_models = get_all_models()
    model_names = list(all_models.keys())

    print("=" * 60)
    print("PREDICTION GENERATOR")
    print("=" * 60)
    print(f"\nAvailable models: {', '.join(model_names)}")

    # Select models
    if args.model1 and args.model2:
        name1, name2 = args.model1, args.model2
        if name1 not in all_models:
            print(f"Error: '{name1}' not found. Available: {model_names}")
            sys.exit(1)
        if name2 not in all_models:
            print(f"Error: '{name2}' not found. Available: {model_names}")
            sys.exit(1)
    else:
        name1 = pick_model_interactive(all_models, "Model 1 (Submission 1)")
        name2 = pick_model_interactive(all_models, "Model 2 (Submission 2)")

    print(f"\n  Submission 1: {name1}")
    print(f"  Submission 2: {name2}")

    # Load data
    print("\n[1/4] Loading data...")
    all_data = load_all_series()
    total = sum(len(v) for v in all_data.values())
    print(f"  Loaded {total} series across {len(FREQUENCIES)} frequencies")

    # Generate predictions for model 1
    print(f"\n[2/4] Running {name1} on all series...")
    preds1 = generate_predictions_single_model(name1, all_models[name1], all_data)

    # Generate predictions for model 2
    print(f"\n[3/4] Running {name2} on all series...")
    preds2 = generate_predictions_single_model(name2, all_models[name2], all_data)

    # Write submission CSVs
    print("\n[4/4] Writing submission files...")
    print(f"\n  Submission 1 ({name1}):")
    generate_submission_csvs(preds1, model_number=1)
    print(f"\n  Submission 2 ({name2}):")
    generate_submission_csvs(preds2, model_number=2)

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
