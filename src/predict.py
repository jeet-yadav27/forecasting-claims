"""Forecast next-year claims and claim-decay trajectories."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.dataset import FEATURE_COLS
from src.models.architectures import build_model
from src.utils.helpers import ROOT as PROJECT_ROOT
from src.utils.helpers import device, ensure_dirs, load_config, set_seed


def _load_best_model(cfg: dict, n_features: int, lookback: int, horizon: int, model_name: str | None = None):
    models_dir = PROJECT_ROOT / cfg["outputs"]["models_dir"]
    if model_name is None:
        best_path = models_dir / "best_model.txt"
        model_name = best_path.read_text(encoding="utf-8").strip() if best_path.exists() else "lstm"
    model = build_model(model_name, n_features, lookback, horizon, cfg)
    ckpt = torch.load(models_dir / f"{model_name}_best.pt", map_location=device(), weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.to(device()).eval()
    scaler = joblib.load(models_dir / "feature_scaler.joblib")
    return model, scaler, model_name


@torch.no_grad()
def forecast_sequences(panel: pd.DataFrame, cfg: dict, model_name: str | None = None) -> pd.DataFrame:
    lookback = cfg["model"]["lookback"]
    horizon = cfg["project"]["horizon_months"]
    model, scaler, used = _load_best_model(cfg, len(FEATURE_COLS), lookback, horizon, model_name)

    rows = []
    group_cols = ["vehicle_model", "region", "fcok_month"]
    for keys, g in panel.groupby(group_cols, sort=False):
        g = g.sort_values("vehicle_age_months")
        if len(g) < lookback:
            continue
        # Use the most recent lookback window to forecast next `horizon` ages
        window = g.iloc[-lookback:]
        x = scaler.transform(window[FEATURE_COLS].astype(float).fillna(0).values)
        xt = torch.from_numpy(x.astype(np.float32)).unsqueeze(0).to(device())
        pred = model(xt).cpu().numpy().ravel()
        start_age = int(window["vehicle_age_months"].iloc[-1]) + 1
        for h, yhat in enumerate(pred):
            rows.append(
                {
                    "vehicle_model": keys[0],
                    "region": keys[1],
                    "fcok_month": keys[2],
                    "vehicle_age_months": start_age + h,
                    "predicted_claim_count": float(max(yhat, 0.0)),
                    "model_name": used,
                }
            )
    return pd.DataFrame(rows)


def aggregate_next_year(forecasts: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    """Roll forecasts up to company-level next-year outlook by model."""
    # Approximate calendar months using latest claim_month + offset via age
    latest = panel["claim_month"].max()
    summary = (
        forecasts.groupby("vehicle_model", as_index=False)
        .agg(
            predicted_claims_next_year=("predicted_claim_count", "sum"),
            cohorts_forecasted=("fcok_month", "nunique"),
            avg_monthly_claims=("predicted_claim_count", "mean"),
        )
    )
    summary["as_of_claim_month"] = latest
    return summary


def build_decay_forecast(panel: pd.DataFrame, forecasts: pd.DataFrame) -> pd.DataFrame:
    """Combine history + forecast to show how claims decline with vehicle age."""
    hist = (
        panel.groupby(["vehicle_model", "vehicle_age_months"], as_index=False)
        .agg(claim_count=("claim_count", "mean"), source=("claim_count", lambda s: "actual"))
    )
    hist["source"] = "actual"
    fut = (
        forecasts.groupby(["vehicle_model", "vehicle_age_months"], as_index=False)
        .agg(claim_count=("predicted_claim_count", "mean"))
    )
    fut["source"] = "forecast"
    decay = pd.concat([hist, fut], ignore_index=True)
    decay = decay.sort_values(["vehicle_model", "vehicle_age_months", "source"])
    return decay


def months_until_low(decay: pd.DataFrame, threshold_frac: float = 0.2) -> pd.DataFrame:
    rows = []
    for model, g in decay.groupby("vehicle_model"):
        # Prefer actuals for peak; use combined mean per age
        age_curve = g.groupby("vehicle_age_months", as_index=False)["claim_count"].mean()
        peak = age_curve["claim_count"].max()
        thresh = peak * threshold_frac
        below = age_curve.loc[age_curve["claim_count"] <= thresh, "vehicle_age_months"]
        m = int(below.min()) if len(below) else int(age_curve["vehicle_age_months"].max())
        rows.append(
            {
                "vehicle_model": model,
                "peak_avg_claims": round(float(peak), 2),
                "low_threshold": round(float(thresh), 2),
                "months_until_claims_low": m,
                "years_until_claims_low": round(m / 12.0, 2),
            }
        )
    return pd.DataFrame(rows)


def plot_decay(decay: pd.DataFrame, out_path: Path) -> None:
    models = sorted(decay["vehicle_model"].unique())
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    axes = axes.ravel()
    for ax, model in zip(axes, models):
        g = decay[decay["vehicle_model"] == model]
        for src, style in [("actual", "-"), ("forecast", "--")]:
            s = g[g["source"] == src]
            if s.empty:
                continue
            ax.plot(s["vehicle_age_months"], s["claim_count"], style, label=src, linewidth=2)
        ax.set_title(model)
        ax.set_xlabel("Vehicle age (months)")
        ax.set_ylabel("Avg claim count")
        ax.legend()
        ax.grid(True, alpha=0.3)
    fig.suptitle("Warranty claim decay: actual vs forecast", fontsize=14)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main(config_path: str | None = None, model_name: str | None = None) -> None:
    cfg = load_config(config_path)
    set_seed(cfg["project"]["random_seed"])
    ensure_dirs(cfg)

    panel_path = PROJECT_ROOT / cfg["data"]["processed_dir"] / "claims_panel.parquet"
    if not panel_path.exists():
        panel_path = PROJECT_ROOT / cfg["data"]["processed_dir"] / "claims_panel.csv"
    panel = pd.read_parquet(panel_path) if panel_path.suffix == ".parquet" else pd.read_csv(panel_path)

    print("Generating 12-month claim forecasts...")
    forecasts = forecast_sequences(panel, cfg, model_name)
    next_year = aggregate_next_year(forecasts, panel)
    decay = build_decay_forecast(panel, forecasts)
    longevity = months_until_low(decay)

    pred_dir = PROJECT_ROOT / cfg["outputs"]["predictions_dir"]
    forecasts.to_csv(pred_dir / "cohort_forecasts_12m.csv", index=False)
    next_year.to_csv(pred_dir / "next_year_summary.csv", index=False)
    decay.to_csv(pred_dir / "claim_decay_actual_vs_forecast.csv", index=False)
    longevity.to_csv(pred_dir / "claims_longevity_summary.csv", index=False)

    plot_decay(decay, PROJECT_ROOT / cfg["outputs"]["figures_dir"] / "claim_decay_curves.png")

    print("\nNext-year predicted claims by model:")
    print(next_year.to_string(index=False))
    print("\nHow long until claims go down (to 20% of peak):")
    print(longevity.to_string(index=False))
    print(f"\nWrote predictions to {pred_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--model", default=None, help="lstm|gru|tcn|nbeats")
    args = parser.parse_args()
    main(args.config, args.model)
