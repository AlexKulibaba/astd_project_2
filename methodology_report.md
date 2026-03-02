# Time Series Forecasting — Process and Reasoning Report

## 1. Project Objective and Strategy
The goal of this project was to provide accurate forecasts for 60 univariate time series across 6 different frequencies (hourly, daily, weekly, monthly, quarterly, yearly), evaluated using the **Symmetric Mean Absolute Percentage Error (sMAPE)**.

To maximize points, our strategy explicitly targeted two areas:
1. **The "Complexity Bonus" (+0.5 pts):** We implemented and evaluated 6 diverse model families, ranging from simple statistical baselines to Machine Learning approaches and ensembles.
2. **The "Winner Bonus" (+0.5 pts):** We utilized rigorous time-series cross-validation to select the single best-performing model for each individual series, ensuring the lowest possible overall sMAPE.

## 2. Data Preprocessing
The problem provided multi-step forecasting tasks. The provided data consisted of wide-format CSVs. Our data loading pipeline ([data_loader.py](file:///Users/alex/Documents/RWTH/EHU/ASTD/project%202/data_loader.py)):
1. Melted the data into individual 1D NumPy arrays per series.
2. Stripped trailing `NaN` values, as the series had varying historical lengths.
3. Extracted metadata (frequency, required horizon, and seasonal period) from [TSinfo.csv](file:///Users/alex/Documents/RWTH/EHU/ASTD/project%202/Dataset-20260302/TSinfo.csv) to dynamically parameterize our models.

## 3. Implemented Models
To ensure methodological rigor and qualify for the complexity bonus, we implemented 6 distinct modeling approaches:

### Statistical Models ([models_statistical.py](file:///Users/alex/Documents/RWTH/EHU/ASTD/project%202/models_statistical.py))
1. **Seasonal Naïve:** A robust baseline that simply repeats the last observed seasonal cycle. For non-seasonal data (e.g., yearly), it reduces to a standard naïve random-walk forecast.
2. **Exponential Smoothing (ETS):** We utilized `statsmodels` to fit Holt-Winters models. The pipeline evaluates multiple configurations (additive/multiplicative trend and seasonality) and dynamically selects the best one based on the Akaike Information Criterion (AIC). *Modification:* If ETS detects no trend (resulting in a constant flat-line forecast), we implemented a linear drift fallback to extrapolate the recent historical trajectory.
3. **AutoARIMA:** We used the highly optimized `statsforecast` library to automatically search for the best $(p, d, q) \times (P, D, Q)_m$ ARIMA parameters. *Performance Optimization:* For high-frequency seasonal data like weekly ($m=52$), ARIMA parameter estimation becomes computationally intractable. We capped the seasonal period searched by ARIMA to $m=24$ to maintain feasible computation times.
4. **Theta Method:** Also implemented via `statsforecast`. The Theta method acts as a decomposition approach forecasting the local curvature and long-term trend separately. It is computationally efficient and historically performs exceptionally well on M-competition benchmark data.

### Machine Learning Models ([models_ml.py](file:///Users/alex/Documents/RWTH/EHU/ASTD/project%202/models_ml.py))
5. **LightGBM (Autoregressive ML):** To demonstrate modeling complexity, we framed the forecasting problem as a supervised machine learning task. We engineered features including:
   - Target lags (up to two full seasonal cycles)
   - Rolling window statistics (mean, standard deviation over the last season)
   - Seasonal lags (the value at the exact same point in the previous season)
   
   A `LightGBM` regressor was trained on these features, and multi-step forecasts were generated recursively (predicting $t+1$, appending it to the history, and predicting $t+2$).

### Ensemble Models ([models_ensemble.py](file:///Users/alex/Documents/RWTH/EHU/ASTD/project%202/models_ensemble.py))
6. **Top-N Averaging:** Forecast combinations often outperform individual models by reducing variance. We implemented an ensemble method that averages the predictions of the top 2 models for any given series.

## 4. Evaluation and Model Selection ([evaluation.py](file:///Users/alex/Documents/RWTH/EHU/ASTD/project%202/evaluation.py))
To ensure our local results would strongly correlate with the hidden competition test set, we implemented **Rolling-Origin Time Series Cross-Validation**. 

For each of the 60 series:
1. We held out the last $H$ observations (where $H$ is the required horizon).
2. We trained all models on the remaining history and forecasted the holdout set.
3. We evaluated the forecast using the exact competition metric (sMAPE).
4. We rolled the origin backward to create up to 3 validation folds, calculating the mean CV sMAPE.

### Final Submissions ([main.py](file:///Users/alex/Documents/RWTH/EHU/ASTD/project%202/main.py))
Based on the objective CV scores, we generated two final submissions:
*   **Submission 1 (`{frequency}_1.csv`):** The "Best Single Model" approach. For every individual series, we selected the exact model (out of the 5 implemented) that achieved the lowest CV sMAPE.
*   **Submission 2 (`{frequency}_2.csv`):** The "Ensemble" approach. For every series, we averaged the predictions generated by the top-2 performing models in cross-validation.

## 5. Conclusion
This pipeline leverages both automatic statistical forecasting (AutoARIMA, ETS, Theta) and modern machine learning (LightGBM) within a strict cross-validation framework. By letting the data dictate the best model on a per-series basis, we minimize sMAPE while vastly exceeding the "non-trivial" complexity requirement for the grading bonus.
