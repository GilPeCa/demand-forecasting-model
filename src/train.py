"""Train and evaluate Scikit-learn demand forecasting models."""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from features import FEATURE_COLS

ROOT_DIR = Path(__file__).resolve().parent.parent
FEATURES_CSV = ROOT_DIR / "data" / "processed" / "features_daily_demand.csv"
REPORTS_DIR = ROOT_DIR / "reports"


def _evaluate(y_true: pd.Series, y_pred) -> dict[str, float]:
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 2),
        "mape_pct": round(float(mean_absolute_percentage_error(y_true, y_pred) * 100), 2),
        "r2": round(float(r2_score(y_true, y_pred)), 3),
    }


def train_and_evaluate(
    features_csv: Path = FEATURES_CSV,
    reports_dir: Path = REPORTS_DIR,
    test_days: int = 60,
) -> dict:
    """Train baseline and Scikit-learn regressors using a chronological train/test split."""
    df = pd.read_csv(features_csv, parse_dates=["date"]).sort_values("date").reset_index(drop=True)

    # Chronological split: never shuffle time-series data
    train_df = df.iloc[:-test_days]
    test_df = df.iloc[-test_days:]

    X_train, y_train = train_df[FEATURE_COLS], train_df["items_sold"]
    X_test, y_test = test_df[FEATURE_COLS], test_df["items_sold"]

    # 1. Naive seasonal baseline (same day last week: lag_7)
    naive_pred = test_df["lag_7"]
    results = {"naive_lag7_baseline": _evaluate(y_test, naive_pred)}
    predictions = {"naive_lag7_baseline": naive_pred}

    # 2. Scikit-learn models
    models = {
        "ridge_regression": Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=10.0))]),
        "random_forest": RandomForestRegressor(n_estimators=200, max_depth=8, random_state=42),
        "gradient_boosting": GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.05, max_depth=3, random_state=42
        ),
    }

    best_name = ""
    best_mae = float("inf")
    best_model = None

    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        metrics = _evaluate(y_test, pred)
        results[name] = metrics
        predictions[name] = pred
        print(f"[train] {name:<22} MAE={metrics['mae']:>6.2f} | RMSE={metrics['rmse']:>6.2f} | MAPE={metrics['mape_pct']:>5.2f}% | R2={metrics['r2']:.3f}")

        if metrics["mae"] < best_mae:
            best_mae = metrics["mae"]
            best_name = name
            best_model = model

    # Extract feature importances from best tree model (or fallback to gradient_boosting)
    tree_model = best_model if hasattr(best_model, "feature_importances_") else models["gradient_boosting"]
    importances = (
        pd.Series(tree_model.feature_importances_, index=FEATURE_COLS)
        .sort_values(ascending=False)
        .round(4)
        .to_dict()
    )

    payload = {
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "test_date_range": f"{test_df['date'].min().date()} to {test_df['date'].max().date()}",
        "best_model": best_name,
        "models": results,
        "feature_importances": importances,
    }
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Plot actual vs forecast + top feature importances
    fig, axes = plt.subplots(2, 1, figsize=(11, 8))

    axes[0].plot(test_df["date"], y_test, label="Actual Demand", color="black", linewidth=2)
    axes[0].plot(test_df["date"], predictions["naive_lag7_baseline"], "--", label="Naive Baseline (lag_7)", alpha=0.7)
    axes[0].plot(test_df["date"], predictions[best_name], label=f"Best Model ({best_name})", color="#2ca02c", linewidth=2)
    axes[0].set_title(f"60-Day Holdout Forecast vs Actual Demand (MAE={best_mae:.2f})")
    axes[0].set_ylabel("Daily Items Sold")
    axes[0].legend()

    top_imp = pd.Series(importances).head(8).sort_values()
    axes[1].barh(top_imp.index, top_imp.values, color="#4c72b0")
    axes[1].set_title("Top 8 Feature Importances")
    axes[1].set_xlabel("Relative Importance")

    plt.tight_layout()
    plot_path = reports_dir / "forecast_vs_actual.png"
    plt.savefig(plot_path, dpi=150)
    plt.close(fig)

    print(f"[train] Best model: {best_name} | Saved metrics.json & {plot_path.name}")
    return payload


if __name__ == "__main__":
    train_and_evaluate()
