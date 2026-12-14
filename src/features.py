"""Feature engineering: lag, rolling window, calendar, and operational features."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DAILY = ROOT_DIR / "data" / "raw" / "daily_demand.csv"
FEATURES_CSV = ROOT_DIR / "data" / "processed" / "features_daily_demand.csv"

FEATURE_COLS = [
    "day_of_week",
    "is_weekend",
    "day_of_month",
    "month",
    "is_november_peak",
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_std_7",
    "rolling_mean_28",
    "prev_day_avg_price",
    "prev_day_avg_freight",
]


def build_features(input_csv: Path = RAW_DAILY, out_csv: Path = FEATURES_CSV) -> pd.DataFrame:
    """Create leak-free time-series and operational features for demand forecasting."""
    df = pd.read_csv(input_csv, parse_dates=["date"]).sort_values("date").reset_index(drop=True)

    # Calendar features
    df["day_of_week"] = df["date"].dt.day_of_week
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["day_of_month"] = df["date"].dt.day
    df["month"] = df["date"].dt.month
    df["is_november_peak"] = ((df["month"] == 11) & (df["day_of_month"] >= 20)).astype(int)

    # Lag features (past demand only)
    for lag in (1, 7, 14, 28):
        df[f"lag_{lag}"] = df["items_sold"].shift(lag)

    # Rolling statistics shifted by 1 day to prevent data leakage
    shifted_demand = df["items_sold"].shift(1)
    df["rolling_mean_7"] = shifted_demand.rolling(7).mean().round(2)
    df["rolling_std_7"] = shifted_demand.rolling(7).std().round(2)
    df["rolling_mean_28"] = shifted_demand.rolling(28).mean().round(2)

    # Lagged operational price & freight context
    df["prev_day_avg_price"] = df["avg_price"].shift(1)
    df["prev_day_avg_freight"] = df["avg_freight"].shift(1)

    df = df.dropna(subset=FEATURE_COLS + ["items_sold"]).reset_index(drop=True)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"[features] Engineered {len(FEATURE_COLS)} features across {len(df)} rows -> {out_csv.name}")
    return df


if __name__ == "__main__":
    build_features()
