"""Reproducible training workflow for next-day Taif rainfall prediction.

Input: taif_next_day_rainfall_2000_2025.csv
Output: metrics, predictions, plots, and interpretable decision-tree rules.

This is a reconstructed implementation based on the retained project notebook,
processed dataset, and research report. It is not claimed to be the deleted
original training script.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor, export_text

FEATURES = [
    "rain_prev_1d_mm", "rain_rolling_3d_mm", "rain_rolling_7d_mm",
    "wet_days_7d", "temp_c_prev_1d", "dewpoint_c_prev_1d",
    "relative_humidity_pct_prev_1d", "pressure_hpa_prev_1d",
    "wind_speed_ms_prev_1d", "wind_rolling_mean_3d",
    "humidity_rolling_mean_3d", "season_sin", "season_cos",
]
TARGET = "target_next_day_rain_mm"


def prepare_data(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    required = {"date", "month", "day_of_year", "rain_prev_1d_mm", "temp_c_prev_1d",
                "dewpoint_c_prev_1d", "pressure_hpa_prev_1d", "wind_speed_ms_prev_1d",
                "relative_humidity_pct_prev_1d", TARGET}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    rain = df["rain_prev_1d_mm"].clip(lower=0)
    df["rain_rolling_3d_mm"] = rain.rolling(3, min_periods=1).sum()
    df["rain_rolling_7d_mm"] = rain.rolling(7, min_periods=1).sum()
    df["wet_days_7d"] = (rain >= 1.0).rolling(7, min_periods=1).sum()
    df["wind_rolling_mean_3d"] = df["wind_speed_ms_prev_1d"].rolling(3, min_periods=1).mean()
    df["humidity_rolling_mean_3d"] = df["relative_humidity_pct_prev_1d"].rolling(3, min_periods=1).mean()
    angle = 2 * np.pi * df["day_of_year"] / 365.25
    df["season_sin"], df["season_cos"] = np.sin(angle), np.cos(angle)
    return df.dropna(subset=FEATURES + [TARGET]).copy()


def metrics(y, pred):
    return {"MAE": float(mean_absolute_error(y, pred)),
            "RMSE": float(np.sqrt(mean_squared_error(y, pred))),
            "R2": float(r2_score(y, pred))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="taif_next_day_rainfall_2000_2025.csv")
    parser.add_argument("--output", default="taif_results")
    args = parser.parse_args()
    data_path, out = Path(args.data), Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    df = prepare_data(data_path)
    # Chronological partitions by target date; no random shuffling.
    train = df[df.date.dt.year <= 2017]
    valid = df[df.date.dt.year.between(2018, 2021)]
    test = df[df.date.dt.year.between(2022, 2025)]
    Xtr, ytr = train[FEATURES], train[TARGET]
    Xv, yv = valid[FEATURES], valid[TARGET]
    Xte, yte = test[FEATURES], test[TARGET]

    models = {
        "Random Forest": RandomForestRegressor(n_estimators=130, min_samples_leaf=25,
            max_features=0.7, random_state=42, n_jobs=-1),
        "Histogram GB": HistGradientBoostingRegressor(max_iter=100, random_state=42),
        "Decision Tree": DecisionTreeRegressor(max_depth=3, min_samples_leaf=140, random_state=42),
    }
    # Ridge uses training-only standardization to avoid leakage.
    scaler = StandardScaler().fit(Xtr)
    ridge = Ridge(alpha=1000.0).fit(scaler.transform(Xtr), ytr)
    models["Ridge"] = (ridge, scaler)

    rows, predictions = [], {}
    for name, model in models.items():
        if isinstance(model, tuple):
            estimator, scale = model
            pv = estimator.predict(scale.transform(Xv))
            pt = estimator.predict(scale.transform(Xte))
        else:
            model.fit(Xtr, ytr)
            pv, pt = model.predict(Xv), model.predict(Xte)
        pt = np.clip(pt, 0, None)
        predictions[name] = pt
        row = {"Model": name, **metrics(yte, pt)}
        row["Validation_RMSE"] = float(np.sqrt(mean_squared_error(yv, np.clip(pv, 0, None))))
        wet = yte >= 1.0
        row["Wet_Day_MAE"] = float(mean_absolute_error(yte[wet], pt[wet])) if wet.any() else np.nan
        rows.append(row)

    # Simple baselines.
    for name, pred in {
        "Always zero": np.zeros(len(yte)),
        "Persistence": Xte["rain_prev_1d_mm"].to_numpy(),
        "Monthly climatology": test.date.dt.month.map(train.assign(_month=train.date.dt.month).groupby("_month")[TARGET].mean()).to_numpy(),
    }.items():
        rows.append({"Model": name, **metrics(yte, np.clip(pred, 0, None)),
                     "Validation_RMSE": np.nan,
                     "Wet_Day_MAE": float(mean_absolute_error(yte[yte >= 1], np.clip(pred, 0, None)[yte.to_numpy() >= 1]))})

    results = pd.DataFrame(rows)
    results.to_csv(out / "model_metrics.csv", index=False)
    pred_df = pd.DataFrame({"date": test.date, "actual_mm": yte.to_numpy(), **{k: v for k, v in predictions.items()}})
    pred_df.to_csv(out / "test_predictions.csv", index=False)

    # Model comparison plot.
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(results["Model"], results["RMSE"])
    ax.set_ylabel("RMSE (mm/day)"); ax.set_title("Independent test performance (2022–2025)")
    ax.tick_params(axis="x", rotation=25); fig.tight_layout(); fig.savefig(out / "01_model_comparison.png", dpi=160); plt.close(fig)

    rf_pred = predictions["Random Forest"]
    fig, ax = plt.subplots(figsize=(6, 6)); ax.scatter(yte, rf_pred, s=10, alpha=.35)
    lim = max(float(yte.max()), float(rf_pred.max())); ax.plot([0, lim], [0, lim], "--")
    ax.set(xlabel="Actual rainfall (mm/day)", ylabel="Predicted rainfall (mm/day)", title="Random Forest: actual vs predicted")
    fig.tight_layout(); fig.savefig(out / "02_actual_vs_predicted.png", dpi=160); plt.close(fig)

    monthly = pred_df.assign(month=pd.to_datetime(pred_df.date).dt.month).groupby("month").agg(
        actual_mean=("actual_mm", "mean"), predicted_mean=("Random Forest", "mean"))
    fig, ax = plt.subplots(figsize=(8, 4)); monthly.plot(kind="bar", ax=ax)
    ax.set(xlabel="Month", ylabel="Mean rainfall (mm/day)", title="Monthly mean rainfall: test period")
    fig.tight_layout(); fig.savefig(out / "03_monthly_test_rainfall.png", dpi=160); plt.close(fig)

    # Ridge gradient-descent demonstration with training-only standardization.
    Xs = scaler.transform(Xtr); Xs = np.column_stack([np.ones(len(Xs)), Xs])
    w = np.zeros(Xs.shape[1]); alpha, eta = 1000.0, 0.045
    losses = []
    for _ in range(600):
        residual = Xs @ w - ytr.to_numpy()
        grad = 2 * Xs.T @ residual / len(ytr)
        grad[1:] += 2 * (alpha / len(ytr)) * w[1:]
        w -= eta * grad
        losses.append(float(np.mean((Xs @ w - ytr.to_numpy()) ** 2) + (alpha / len(ytr)) * np.sum(w[1:] ** 2)))
    fig, ax = plt.subplots(figsize=(7, 4)); ax.plot(losses)
    ax.set(xlabel="Iteration", ylabel="Regularized training loss", title="Ridge gradient descent")
    fig.tight_layout(); fig.savefig(out / "04_gradient_descent_loss.png", dpi=160); plt.close(fig)

    tree = DecisionTreeRegressor(max_depth=3, min_samples_leaf=140, random_state=42).fit(Xtr, ytr)
    tree_rules = export_text(tree, feature_names=FEATURES)
    (out / "decision_tree_rules.txt").write_text(tree_rules, encoding="utf-8")
    # Machine-readable leaf table.
    leaf_ids = tree.apply(Xtr)
    leaf_table = pd.DataFrame({"leaf_id": leaf_ids, "target": ytr.to_numpy()}).groupby("leaf_id").agg(
        predicted_next_day_rain_mm=("target", "mean"), training_samples=("target", "size")).reset_index()
    leaf_table.to_csv(out / "decision_table_from_tree.csv", index=False)
    fig, ax = plt.subplots(figsize=(18, 9)); from sklearn.tree import plot_tree
    plot_tree(tree, feature_names=FEATURES, filled=False, rounded=True, fontsize=7, ax=ax)
    fig.tight_layout(); fig.savefig(out / "05_decision_tree.png", dpi=160); plt.close(fig)

    summary = {"rows_after_feature_preparation": len(df), "train_rows": len(train),
               "validation_rows": len(valid), "test_rows": len(test),
               "features": FEATURES, "metrics": results.to_dict(orient="records")}
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(results.to_string(index=False))
    print(f"\nSaved outputs to: {out.resolve()}")

if __name__ == "__main__":
    main()
