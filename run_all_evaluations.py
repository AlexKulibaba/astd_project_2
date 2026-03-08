"""
run_all_evaluations.py — Run time-series CV for all models × all series.

Outputs results/smape_matrix.csv with one row per series and one column per model.

Usage:
    python3 run_all_evaluations.py
"""

import os
import sys
import time
import numpy as np
import pandas as pd

# Add project root so we can import modules
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "models"))

from data_loader import load_all_series, SEASONAL_PERIODS, HORIZONS, FREQUENCIES
from evaluation import time_series_cv
from models_statistical import STATISTICAL_MODELS
from models_ml import ML_MODELS
from models_deep import DEEP_MODELS

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")


def get_all_models():
    """Return combined dict of all models."""
    all_models = {}
    all_models.update(STATISTICAL_MODELS)
    all_models.update(ML_MODELS)
    all_models.update(DEEP_MODELS)
    return all_models


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    output_path = os.path.join(RESULTS_DIR, "smape_matrix.csv")

    all_models = get_all_models()
    model_names = list(all_models.keys())

    print("=" * 65)
    print("FULL CV EVALUATION")
    print("=" * 65)
    print(f"Models: {', '.join(model_names)}")
    print(f"Output: {output_path}")
    print()

    # Load data
    print("Loading data...")
    all_data = load_all_series()
    total = sum(len(v) for v in all_data.values())
    print(f"  {total} series across {len(FREQUENCIES)} frequencies\n")

    # Evaluate
    rows = []
    total_done = 0

    for freq in FREQUENCIES:
        series_dict = all_data[freq]
        horizon = HORIZONS[freq]
        sp = SEASONAL_PERIODS[freq]

        print(f"--- {freq.upper()} (horizon={horizon}, sp={sp}) ---")

        for sid in sorted(series_dict.keys(), key=lambda x: int(x[1:])):
            series = series_dict[sid]
            row = {"series_id": sid, "frequency": freq, "length": len(series)}

            for model_name in model_names:
                model_fn = all_models[model_name]
                t0 = time.time()
                try:
                    score = time_series_cv(series, model_fn, horizon, sp, n_splits=3)
                except Exception as e:
                    score = 200.0  # worst case
                elapsed = time.time() - t0
                row[model_name] = round(score, 2)
                status = f"{score:.2f}" if score < 200 else "FAIL"
                print(f"  {sid:6s} | {model_name:12s} | sMAPE={status:>8s} | {elapsed:.1f}s")

            total_done += 1
            # Save incrementally so we don't lose progress
            rows.append(row)
            df = pd.DataFrame(rows)
            df.to_csv(output_path, index=False)

        print()

    # Final summary
    df = pd.DataFrame(rows)
    print("=" * 65)
    print("SUMMARY — Mean sMAPE per model per frequency")
    print("=" * 65)
    for freq in FREQUENCIES:
        freq_df = df[df["frequency"] == freq]
        means = {m: freq_df[m].mean() for m in model_names}
        best = min(means, key=means.get)
        scores_str = "  ".join(f"{m}={means[m]:.1f}" for m in model_names)
        print(f"  {freq:12s}: {scores_str}  → best: {best}")

    print(f"\nOverall mean sMAPE:")
    for m in model_names:
        print(f"  {m:15s}: {df[m].mean():.2f}")

    best_overall = min(model_names, key=lambda m: df[m].mean())
    print(f"\n  Best overall: {best_overall} ({df[best_overall].mean():.2f})")
    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
