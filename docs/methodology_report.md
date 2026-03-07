# Time Series Forecasting — Process and Reasoning Report

## 1. Project Objective and Strategy
The goal of this project is to provide accurate forecasts for 60 univariate time series across 6 different frequencies (hourly, daily, weekly, monthly, quarterly, yearly), evaluated using **sMAPE**.

Our strategy combines classical statistical methods, gradient-boosted machine learning, and modern deep learning to maximise prediction diversity and select the best model per series.

## 2. Data Preprocessing
The data consists of wide-format CSVs with 10 series per frequency. Our loading pipeline ([data_loader.py](file:///Users/alex/Documents/RWTH/EHU/ASTD/project%202/data_loader.py)):
1. Parses each row into a 1D NumPy array, stripping trailing `NaN` values.
2. Extracts metadata (frequency, horizon, seasonal period) from [TSinfo.csv](file:///Users/alex/Documents/RWTH/EHU/ASTD/project%202/Dataset-20260302/TSinfo.csv).

## 3. Implemented Models

### Statistical Baseline ([models_statistical.py](file:///Users/alex/Documents/RWTH/EHU/ASTD/project%202/models_statistical.py))
1. **AutoARIMA:** Automatic $(p, d, q) \times (P, D, Q)_m$ selection via the `statsforecast` library. Seasonal period is capped at $m=24$ for computational feasibility on high-frequency data.

### Shallow ML Models ([models_ml.py](file:///Users/alex/Documents/RWTH/EHU/ASTD/project%202/models_ml.py))
Both ML models use the same feature engineering pipeline:
- Target lags (up to 2 full seasonal cycles)
- Rolling mean and standard deviation over one seasonal window
- Seasonal lag (same point in previous season)

Forecasts are generated recursively (predict $t+1$, append, predict $t+2$, ...).

2. **LightGBM:** Gradient boosted decision trees optimised for speed. 200 estimators, max depth 6, learning rate 0.05.
3. **XGBoost:** Alternative gradient boosted trees with slightly different regularisation. Same hyperparameter configuration for fair comparison.

### Deep Learning Models ([models_deep.py](file:///Users/alex/Documents/RWTH/EHU/ASTD/project%202/models_deep.py))
All deep learning models use the [NeuralForecast](https://github.com/Nixtla/neuralforecast) library with standardised scaling, 300 training steps, and CPU acceleration.

4. **N-BEATS (Neural Basis Expansion Analysis):** Pure neural architecture with backward/forward residual links and learnable basis functions. Designed specifically for time series — no recurrence or attention.
5. **PatchTST (Patch Time Series Transformer):** Transformer-based model that segments the input into patches for efficient long-range dependency modelling. Uses channel-independence for univariate data.
6. **TFT (Temporal Fusion Transformer):** Attention-based architecture with variable selection networks, gating mechanisms, and interpretable multi-head attention.

## 4. Evaluation ([evaluation.py](file:///Users/alex/Documents/RWTH/EHU/ASTD/project%202/evaluation.py))
We use **Rolling-Origin Time Series Cross-Validation** with 3 folds. For each fold, we hold out the last $H$ observations, train on the remainder, and compute sMAPE. The mean across folds is the final CV score.

## 5. Submission Generation
We provide two submission approaches:

**Prediction script** ([predict.py](file:///Users/alex/Documents/RWTH/EHU/ASTD/project%202/predict.py)):
- Pick any two of the 6 models (interactively or via `--model1`/`--model2` flags)
- Generate predictions for all 60 series
- Output `{frequency}_1.csv` and `{frequency}_2.csv`


## 6. Analysis and Visualisation
- [compare_models.py](file:///Users/alex/Documents/RWTH/EHU/ASTD/project%202/compare_models.py): Run all 6 models on selected series and compare predictions visually with CV scores.
- [validate_submissions.py](file:///Users/alex/Documents/RWTH/EHU/ASTD/project%202/validate_submissions.py): Grid view of all series with both submission predictions overlaid on historical data.
- [visualize_all_grids.ipynb](file:///Users/alex/Documents/RWTH/EHU/ASTD/project%202/visualize_all_grids.ipynb): Raw data exploration in 3-wide grid layout.
