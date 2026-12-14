# demand-forecasting-model

Predictive machine learning pipeline in **Python (`Scikit-learn`, `pandas`, `matplotlib`)** to forecast daily supply-chain demand from historical Olist operational data.

## Pipeline Overview

```text
supply-chain-data-pipeline/data/processed/fact_order_items.csv
   └──► src/prepare_data.py  (aggregate to continuous daily demand series)
   └──► src/eda.py           (summary stats + trend/weekly/monthly plots)
   └──► src/features.py      (leak-free lags, rolling windows, calendar features)
   └──► src/train.py         (chronological split: Baseline vs Ridge vs RF vs GBR)
```

## Project Structure

```text
demand-forecasting-model/
├── data/
│   ├── raw/                 # daily_demand.csv (ignored in .gitignore)
│   └── processed/           # features_daily_demand.csv (ignored in .gitignore)
├── src/
│   ├── prepare_data.py      # Builds 602-day operational demand series
│   ├── eda.py               # Exploratory Data Analysis & visualizations
│   ├── features.py          # Feature engineering (lags, rolling stats, calendar)
│   └── train.py             # Model training, evaluation, and forecast plot
├── reports/
│   ├── eda_summary.json
│   ├── eda_demand_patterns.png
│   ├── metrics.json
│   └── forecast_vs_actual.png
├── requirements.txt
└── README.md
```

## Exploratory Data Analysis (EDA)

- **Window:** `2017-01-05` to `2018-08-29` (**602 days**; canceled orders excluded).
- **Daily volume:** Mean **185.63 items/day** (median **170**, min **4**, max **1,366**).
- **Weekday vs. Weekend:** Weekdays average **200.84 items/day** vs. **147.61** on weekends (+36% higher weekday demand).
- **Seasonal peak:** Black Friday (**2017-11-24**) reached **1,366 items sold** (7.4× the daily average), with elevated volume through **2017-11-28**.

![EDA Demand Patterns](reports/eda_demand_patterns.png)

## Feature Engineering

All lagged and rolling features are shifted by at least 1 day to prevent **data leakage**:
- **Calendar:** `day_of_week`, `is_weekend`, `day_of_month`, `month`, `is_november_peak`
- **Lags:** `lag_1`, `lag_7`, `lag_14`, `lag_28`
- **Rolling windows (shifted 1 day):** `rolling_mean_7`, `rolling_std_7`, `rolling_mean_28`
- **Operational context (shifted 1 day):** `prev_day_avg_price`, `prev_day_avg_freight`

## Model Results (60-Day Chronological Holdout: `2018-07-01` to `2018-08-29`)

| Model | MAE | RMSE | MAPE (%) | R² |
| --- | ---: | ---: | ---: | ---: |
| Naive Seasonal Baseline (`lag_7`) | 77.08 | 94.30 | 67.80% | -0.022 |
| **Ridge Regression (`StandardScaler` + `Ridge`)** | **41.06** | **50.72** | **30.65%** | **0.704** |
| Random Forest (`n_estimators=200`, `max_depth=8`) | 43.20 | 54.03 | 37.39% | 0.665 |
| Gradient Boosting (`n_estimators=200`, `max_depth=3`) | 43.64 | 73.71 | 30.91% | 0.376 |

- **Ridge Regression** reduced MAE by **46.7%** compared to the naive `lag_7` baseline (`77.08` → `41.06`) and achieved **R² = 0.704** (linear regularization generalizes well on a 514-row daily series without overfitting spikes).
- **Top drivers (tree feature importance):** `lag_1` (36.8%), `rolling_mean_7` (32.4%), `lag_7` (8.9%), `day_of_week` (8.5%), and `is_november_peak` (5.4%).

![Forecast vs Actual](reports/forecast_vs_actual.png)

## How to Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python src/prepare_data.py
python src/eda.py
python src/features.py
python src/train.py
```
