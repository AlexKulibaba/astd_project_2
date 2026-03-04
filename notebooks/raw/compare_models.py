"""
compare_models.ipynb — Notebook for comparing all model predictions.

Run all cells to:
1. Select a subset of time series
2. Run all 6 models on each selected series
3. Plot historical data + all model forecasts overlaid
4. Show sMAPE table for easy model comparison
"""
# %%
import numpy as np
import matplotlib.pyplot as plt
from data_loader import load_all_series, load_tsinfo, SEASONAL_PERIODS, HORIZONS, FREQUENCIES
from models_statistical import STATISTICAL_MODELS
from models_ml import ML_MODELS
from models_deep import DEEP_MODELS
from evaluation import smape, time_series_cv
import warnings
warnings.filterwarnings("ignore")

# Combine all models
ALL_MODELS = {}
ALL_MODELS.update(STATISTICAL_MODELS)
ALL_MODELS.update(ML_MODELS)
ALL_MODELS.update(DEEP_MODELS)

print(f"Models loaded: {list(ALL_MODELS.keys())}")

# %%
# Load data
all_data = load_all_series()
tsinfo = load_tsinfo()
total = sum(len(v) for v in all_data.values())
print(f"Loaded {total} series across {len(FREQUENCIES)} frequencies")
print(tsinfo.head())

# %%
# === CONFIGURE: Pick which series to analyse ===
# Option A: One per frequency (default)
SELECTED_SERIES = ["H1", "D1", "W1", "M1", "Q1", "Y1"]

# Option B: Focus on a specific frequency (uncomment to use)
# SELECTED_SERIES = ["M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9", "M10"]

# Option C: Hand-pick any series
# SELECTED_SERIES = ["H3", "D7", "W5", "M2", "Q8", "Y4"]

print(f"Will analyse: {SELECTED_SERIES}")

# %%
# Run all models on selected series
from data_loader import get_frequency_for_series

results = {}  # {sid: {model_name: prediction}}
cv_scores = {}  # {sid: {model_name: sMAPE}}

for sid in SELECTED_SERIES:
    freq = get_frequency_for_series(sid)
    if freq is None:
        print(f"  Skipping {sid}: unknown frequency")
        continue

    series = all_data[freq][sid]
    horizon = HORIZONS[freq]
    sp = SEASONAL_PERIODS[freq]

    print(f"\n{sid} ({freq}, len={len(series)}, h={horizon}, sp={sp})")

    results[sid] = {}
    cv_scores[sid] = {}

    for model_name, model_fn in ALL_MODELS.items():
        try:
            pred = model_fn(series, horizon, sp)
            pred = np.asarray(pred, dtype=float)
            results[sid][model_name] = pred

            # Cross-validation score
            score = time_series_cv(series, model_fn, horizon, sp, n_splits=3)
            cv_scores[sid][model_name] = score
            print(f"    {model_name:15s}: CV sMAPE = {score:.2f}%")
        except Exception as e:
            print(f"    {model_name:15s}: FAILED — {e}")
            cv_scores[sid][model_name] = float("nan")

# %%
# Plot: each series with all model predictions overlaid
COLORS = {
    "AutoARIMA": "#e74c3c",
    "LightGBM": "#2ecc71",
    "XGBoost": "#3498db",
    "NBEATS": "#9b59b6",
    "PatchTST": "#f39c12",
    "TFT": "#1abc9c",
}

for sid in results:
    freq = get_frequency_for_series(sid)
    series = all_data[freq][sid]
    horizon = HORIZONS[freq]
    category = tsinfo.loc[sid, "category"] if sid in tsinfo.index else "?"

    fig, ax = plt.subplots(figsize=(14, 5))

    # Plot last 3x horizon of historical data for context
    context = min(3 * horizon, len(series))
    hist_x = np.arange(len(series) - context, len(series))
    ax.plot(hist_x, series[-context:], "k-", linewidth=1.5, label="Historical", alpha=0.8)

    # Plot forecasts
    fcast_x = np.arange(len(series), len(series) + horizon)
    for model_name, pred in results[sid].items():
        color = COLORS.get(model_name, "#95a5a6")
        score = cv_scores[sid].get(model_name, float("nan"))
        label = f"{model_name} (sMAPE={score:.1f}%)" if not np.isnan(score) else model_name
        ax.plot(fcast_x, pred, linewidth=1.8, label=label, color=color, alpha=0.85)

    # Divider line
    ax.axvline(x=len(series) - 0.5, color="gray", linestyle="--", alpha=0.5)

    ax.set_title(f"{sid} — {category} ({freq})", fontsize=13, fontweight="bold")
    ax.set_xlabel("Time step")
    ax.set_ylabel("Value")
    ax.legend(fontsize=8, loc="upper left", framealpha=0.9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

# %%
# Summary table: sMAPE per model per series
import pandas as pd

if cv_scores:
    df_scores = pd.DataFrame(cv_scores).T
    df_scores.index.name = "Series"

    # Highlight the best model per series
    print("\n=== Cross-Validation sMAPE (%) ===")
    print("(Lower is better. Best per series marked with *)\n")

    for sid in df_scores.index:
        row = df_scores.loc[sid]
        best_model = row.idxmin()
        parts = []
        for model in row.index:
            val = row[model]
            marker = " *" if model == best_model else "  "
            parts.append(f"{model}: {val:6.2f}{marker}")
        print(f"  {sid:5s} | {' | '.join(parts)}")

    print("\n=== Mean sMAPE across selected series ===")
    means = df_scores.mean()
    for model in means.index:
        print(f"  {model:15s}: {means[model]:.2f}%")
    print(f"\n  Best overall: {means.idxmin()} ({means.min():.2f}%)")
