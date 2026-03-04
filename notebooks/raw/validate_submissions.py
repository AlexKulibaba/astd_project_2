"""
validate_submissions.py — Validate submission CSVs visually.

Loads historical data and both submission predictions, then plots
them together in a 3-wide grid for visual validation before final submission.
"""
# %%
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from data_loader import load_all_series, load_tsinfo, HORIZONS, FREQUENCIES

# %%
# Load all historical data
all_data = load_all_series()
tsinfo = load_tsinfo()
SUBMISSION_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "submissions")

# Load submission CSVs
submissions = {}
for model_num in [1, 2]:
    submissions[model_num] = {}
    for freq in FREQUENCIES:
        filepath = os.path.join(SUBMISSION_DIR, f"{freq}_{model_num}.csv")
        if os.path.exists(filepath):
            df = pd.read_csv(filepath)
            for _, row in df.iterrows():
                sid = row.iloc[0]
                preds = row.iloc[1:].values.astype(float)
                submissions[model_num][sid] = preds

print(f"Submission 1: {len(submissions[1])} series loaded")
print(f"Submission 2: {len(submissions[2])} series loaded")

# %%
# Plot each frequency as a 3-wide grid with both submissions overlaid
for freq in FREQUENCIES:
    series_dict = all_data[freq]
    horizon = HORIZONS[freq]
    sorted_ids = sorted(series_dict.keys(), key=lambda x: int(x[1:]))

    n = len(sorted_ids)
    ncols = 3
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(18, 4 * nrows))
    fig.suptitle(f"{freq.upper()} Series — Submissions Validation",
                 fontsize=16, fontweight="bold", y=1.02)

    if nrows == 1:
        axes = axes.reshape(1, -1)

    for idx, sid in enumerate(sorted_ids):
        row_idx = idx // ncols
        col_idx = idx % ncols
        ax = axes[row_idx, col_idx]

        series = series_dict[sid]
        category = tsinfo.loc[sid, "category"] if sid in tsinfo.index else "?"

        # Plot last 3x horizon of historical data
        context = min(3 * horizon, len(series))
        hist_x = np.arange(len(series) - context, len(series))
        ax.plot(hist_x, series[-context:], "k-", linewidth=1.2,
                label="Historical", alpha=0.8)

        # Plot submissions
        fcast_x = np.arange(len(series), len(series) + horizon)

        if sid in submissions[1]:
            ax.plot(fcast_x, submissions[1][sid], linewidth=1.8,
                    label="Submission 1", color="#e74c3c", alpha=0.85)

        if sid in submissions[2]:
            ax.plot(fcast_x, submissions[2][sid], linewidth=1.8,
                    label="Submission 2", color="#3498db", alpha=0.85)

        # Divider
        ax.axvline(x=len(series) - 0.5, color="gray", linestyle="--", alpha=0.4)

        ax.set_title(f"{sid} — {category}", fontsize=10, fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7, loc="upper left")

    # Hide unused subplots
    for idx in range(n, nrows * ncols):
        row_idx = idx // ncols
        col_idx = idx % ncols
        axes[row_idx, col_idx].set_visible(False)

    plt.tight_layout()
    plt.show()

# %%
# Quick numerical check
print("\n=== Submission File Validation ===\n")
for model_num in [1, 2]:
    print(f"Submission {model_num}:")
    for freq in FREQUENCIES:
        filepath = os.path.join(SUBMISSION_DIR, f"{freq}_{model_num}.csv")
        if os.path.exists(filepath):
            df = pd.read_csv(filepath)
            has_nan = df.iloc[:, 1:].isnull().any().any()
            n_series = len(df)
            n_cols = len(df.columns) - 1
            status = "✓" if not has_nan and n_series == 10 else "✗"
            print(f"  {status} {freq:12s}: {n_series} series, {n_cols} forecasts"
                  + (" [HAS NaN!]" if has_nan else ""))
        else:
            print(f"  ✗ {freq:12s}: MISSING")
    print()
