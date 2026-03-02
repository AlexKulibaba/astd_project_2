"""
data_loader.py — Load and preprocess all competition time series data.

Reads the wide-format CSVs (one row = one series) and TSinfo.csv metadata.
Provides a clean interface for the rest of the pipeline.
"""

import pandas as pd
import numpy as np
import os

DATA_DIR = os.path.join(os.path.dirname(__file__), "Dataset-20260302")

FREQUENCIES = ["hourly", "daily", "weekly", "monthly", "quarterly", "yearly"]

# Seasonal periods for each frequency
SEASONAL_PERIODS = {
    "hourly": 24,
    "daily": 7,
    "weekly": 52,
    "monthly": 12,
    "quarterly": 4,
    "yearly": 1,
}

# Required forecasting horizons
HORIZONS = {
    "hourly": 48,
    "daily": 14,
    "weekly": 13,
    "monthly": 18,
    "quarterly": 8,
    "yearly": 6,
}


def load_tsinfo():
    """Load TSinfo.csv and return a DataFrame with series metadata."""
    path = os.path.join(DATA_DIR, "TSinfo.csv")
    df = pd.read_csv(path)
    df = df.set_index("ID")
    return df


def load_series(frequency):
    """
    Load a single frequency CSV file.

    Returns:
        dict: {series_id: np.array of values} with NaNs removed from the end.
    """
    filename = f"train_{frequency}.csv"
    path = os.path.join(DATA_DIR, filename)
    df = pd.read_csv(path)

    series_dict = {}
    for _, row in df.iterrows():
        series_id = row.iloc[0]
        values = row.iloc[1:].values.astype(float)
        # Remove trailing NaNs (series can have different lengths)
        mask = ~np.isnan(values)
        if mask.any():
            last_valid = np.where(mask)[0][-1]
            values = values[: last_valid + 1]
        series_dict[series_id] = values

    return series_dict


def load_all_series():
    """
    Load all frequencies.

    Returns:
        dict: {frequency: {series_id: np.array}}
    """
    all_data = {}
    for freq in FREQUENCIES:
        all_data[freq] = load_series(freq)
    return all_data


def get_frequency_for_series(series_id):
    """Get the frequency string from a series ID prefix."""
    prefix_map = {"H": "hourly", "D": "daily", "W": "weekly",
                  "M": "monthly", "Q": "quarterly", "Y": "yearly"}
    return prefix_map.get(series_id[0], None)


if __name__ == "__main__":
    # Quick sanity check
    tsinfo = load_tsinfo()
    print(f"TSinfo loaded: {len(tsinfo)} series")
    print(tsinfo.head())
    print()

    all_data = load_all_series()
    for freq, series_dict in all_data.items():
        lengths = [len(v) for v in series_dict.values()]
        print(f"{freq:12s}: {len(series_dict)} series, "
              f"lengths {min(lengths)}-{max(lengths)}")
