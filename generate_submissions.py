"""
generate_submissions.py — Generate competition submission CSV files.

Creates submission files in the required format:
    - One CSV per frequency per model
    - File naming: {frequency}_1.csv, {frequency}_2.csv
    - Each row: ID, forecast_1, forecast_2, ..., forecast_h
"""

import os
import numpy as np
import pandas as pd

SUBMISSION_DIR = os.path.join(os.path.dirname(__file__), "submissions")


def generate_submission_csvs(predictions, model_number, frequencies_order=None):
    """
    Write submission CSVs for one model.

    Args:
        predictions: dict of {series_id: np.array of forecasts}
        model_number: int (1 or 2)
        frequencies_order: optional list of frequency names
    """
    os.makedirs(SUBMISSION_DIR, exist_ok=True)

    if frequencies_order is None:
        frequencies_order = ["hourly", "daily", "weekly", "monthly", "quarterly", "yearly"]

    # Group predictions by frequency prefix
    prefix_to_freq = {"H": "hourly", "D": "daily", "W": "weekly",
                      "M": "monthly", "Q": "quarterly", "Y": "yearly"}

    freq_groups = {f: {} for f in frequencies_order}
    for sid, preds in predictions.items():
        prefix = sid[0]
        freq = prefix_to_freq.get(prefix)
        if freq:
            freq_groups[freq][sid] = preds

    for freq in frequencies_order:
        group = freq_groups[freq]
        if not group:
            continue

        # Sort by numeric part of ID (e.g., H1, H2, ..., H10)
        sorted_ids = sorted(group.keys(), key=lambda x: int(x[1:]))

        rows = []
        for sid in sorted_ids:
            forecast = group[sid]
            row = [sid] + list(forecast)
            rows.append(row)

        # Create DataFrame
        h = len(rows[0]) - 1  # horizon
        cols = ["ID"] + [f"V{i+1}" for i in range(h)]
        df = pd.DataFrame(rows, columns=cols)

        # Write CSV
        filename = f"{freq}_{model_number}.csv"
        filepath = os.path.join(SUBMISSION_DIR, filename)
        df.to_csv(filepath, index=False)
        print(f"  ✓ Written {filename} ({len(df)} series, horizon={h})")


def validate_submissions():
    """
    Validate that all submission files exist and have correct format.

    Returns:
        bool: True if all valid
    """
    expected_horizons = {
        "hourly": 48, "daily": 14, "weekly": 13,
        "monthly": 18, "quarterly": 8, "yearly": 6,
    }

    all_valid = True
    for model_num in [1, 2]:
        print(f"\nValidating Model {model_num}:")
        for freq, expected_h in expected_horizons.items():
            filename = f"{freq}_{model_num}.csv"
            filepath = os.path.join(SUBMISSION_DIR, filename)

            if not os.path.exists(filepath):
                print(f"  ✗ {filename} — MISSING")
                all_valid = False
                continue

            df = pd.read_csv(filepath)
            n_rows = len(df)
            n_cols = len(df.columns) - 1  # exclude ID column

            issues = []
            if n_rows != 10:
                issues.append(f"expected 10 rows, got {n_rows}")
            if n_cols != expected_h:
                issues.append(f"expected {expected_h} columns, got {n_cols}")

            # Check for NaN
            if df.iloc[:, 1:].isnull().any().any():
                issues.append("contains NaN values")

            # Check for constant predictions
            for _, row in df.iterrows():
                vals = row.iloc[1:].values.astype(float)
                if np.std(vals) == 0:
                    issues.append(f"constant prediction for {row.iloc[0]}")

            if issues:
                print(f"  ✗ {filename} — {'; '.join(issues)}")
                all_valid = False
            else:
                print(f"  ✓ {filename} — OK ({n_rows} series, {n_cols} forecasts)")

    return all_valid


if __name__ == "__main__":
    validate_submissions()
