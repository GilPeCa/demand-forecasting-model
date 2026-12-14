"""Prepare daily supply-chain demand time series from Olist operational data."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE = (
    ROOT_DIR.parent / "supply-chain-data-pipeline" / "data" / "processed" / "fact_order_items.csv"
)
OUTPUT_PATH = ROOT_DIR / "data" / "raw" / "daily_demand.csv"


def prepare_daily_demand(source_csv: Path = DEFAULT_SOURCE, out_csv: Path = OUTPUT_PATH) -> pd.DataFrame:
    """Aggregate order-item records into a continuous daily demand series."""
    if not source_csv.is_file():
        raise FileNotFoundError(
            f"Source dataset not found at {source_csv}. "
            "Run supply-chain-data-pipeline/src/pipeline.py first."
        )

    df = pd.read_csv(
        source_csv,
        usecols=["order_id", "order_purchase_timestamp", "price", "freight_value", "order_status"],
    )
    df = df[df["order_status"] != "canceled"].copy()
    df["date"] = pd.to_datetime(df["order_purchase_timestamp"]).dt.floor("D")

    daily = (
        df.groupby("date", as_index=True)
        .agg(
            items_sold=("order_id", "count"),
            orders_count=("order_id", "nunique"),
            total_gmv=("price", "sum"),
            avg_price=("price", "mean"),
            avg_freight=("freight_value", "mean"),
        )
        .sort_index()
    )

    # Keep the dense operational window (2017-01-01 to 2018-08-29; excludes sparse 2016 ramp-up & partial tail)
    daily = daily.loc["2017-01-01":"2018-08-29"]

    # Reindex to a continuous daily calendar so lag/rolling windows align with real days
    full_range = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    daily = daily.reindex(full_range)
    daily.index.name = "date"

    daily[["items_sold", "orders_count", "total_gmv"]] = daily[
        ["items_sold", "orders_count", "total_gmv"]
    ].fillna(0)
    daily[["avg_price", "avg_freight"]] = daily[["avg_price", "avg_freight"]].ffill().bfill()
    daily["items_sold"] = daily["items_sold"].astype(int)
    daily["orders_count"] = daily["orders_count"].astype(int)
    daily[["total_gmv", "avg_price", "avg_freight"]] = daily[
        ["total_gmv", "avg_price", "avg_freight"]
    ].round(2)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    daily.to_csv(out_csv)
    print(f"[prepare_data] Saved {len(daily)} daily rows ({daily.index.min().date()} to {daily.index.max().date()}) -> {out_csv.name}")
    return daily


if __name__ == "__main__":
    prepare_daily_demand()
