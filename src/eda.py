"""Exploratory Data Analysis (EDA) on daily Olist supply-chain demand."""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DAILY = ROOT_DIR / "data" / "raw" / "daily_demand.csv"
REPORTS_DIR = ROOT_DIR / "reports"


def run_eda(input_csv: Path = RAW_DAILY, reports_dir: Path = REPORTS_DIR) -> dict:
    """Compute EDA statistics and generate demand pattern visualizations."""
    df = pd.read_csv(input_csv, parse_dates=["date"]).sort_values("date")
    df["day_of_week"] = df["date"].dt.day_name()
    df["dow_num"] = df["date"].dt.day_of_week
    df["month"] = df["date"].dt.month
    df["is_weekend"] = df["dow_num"] >= 5
    df["ma_7"] = df["items_sold"].rolling(7).mean()
    df["ma_30"] = df["items_sold"].rolling(30).mean()

    dow_avg = df.groupby(["dow_num", "day_of_week"])["items_sold"].mean().reset_index()
    month_avg = df.groupby("month")["items_sold"].mean()
    top_days = df.nlargest(5, "items_sold")[["date", "items_sold", "orders_count", "total_gmv"]].copy()
    top_days["date"] = top_days["date"].dt.strftime("%Y-%m-%d")

    summary = {
        "total_days": int(len(df)),
        "date_start": df["date"].min().strftime("%Y-%m-%d"),
        "date_end": df["date"].max().strftime("%Y-%m-%d"),
        "mean_daily_items": round(float(df["items_sold"].mean()), 2),
        "median_daily_items": round(float(df["items_sold"].median()), 2),
        "std_daily_items": round(float(df["items_sold"].std()), 2),
        "min_daily_items": int(df["items_sold"].min()),
        "max_daily_items": int(df["items_sold"].max()),
        "weekday_avg_items": round(float(df.loc[~df["is_weekend"], "items_sold"].mean()), 2),
        "weekend_avg_items": round(float(df.loc[df["is_weekend"], "items_sold"].mean()), 2),
        "top_5_peak_days": top_days.to_dict(orient="records"),
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # 3-panel EDA plot
    fig, axes = plt.subplots(3, 1, figsize=(11, 10))

    axes[0].plot(df["date"], df["items_sold"], alpha=0.4, label="Daily Items Sold", color="#4c72b0")
    axes[0].plot(df["date"], df["ma_7"], label="7-Day Moving Avg", color="#dd8452", linewidth=1.8)
    axes[0].plot(df["date"], df["ma_30"], label="30-Day Moving Avg", color="#2ca02c", linewidth=2.0)
    axes[0].set_title("Daily Supply-Chain Demand Over Time (Olist)")
    axes[0].set_ylabel("Items Sold")
    axes[0].legend()

    axes[1].bar(dow_avg["day_of_week"], dow_avg["items_sold"], color="#4c72b0")
    axes[1].set_title("Average Daily Demand by Day of Week")
    axes[1].set_ylabel("Avg Items Sold")

    axes[2].bar(month_avg.index.astype(str), month_avg.values, color="#55a868")
    axes[2].set_title("Average Daily Demand by Month (Seasonality)")
    axes[2].set_xlabel("Month")
    axes[2].set_ylabel("Avg Items Sold")

    plt.tight_layout()
    plot_path = reports_dir / "eda_demand_patterns.png"
    plt.savefig(plot_path, dpi=150)
    plt.close(fig)

    print(f"[eda] Mean daily items: {summary['mean_daily_items']} | Weekday: {summary['weekday_avg_items']} vs Weekend: {summary['weekend_avg_items']}")
    print(f"[eda] Saved summary and plot -> {plot_path.name}")
    return summary


if __name__ == "__main__":
    run_eda()
