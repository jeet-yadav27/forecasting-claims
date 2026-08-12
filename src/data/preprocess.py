"""Build claim-decay panel features from production, claims, odometer."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from src.utils.helpers import ROOT, ensure_dirs, load_config


def _to_period(s: pd.Series) -> pd.Series:
    return pd.PeriodIndex(s.astype(str), freq="M").astype(str)


def load_raw_tables(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    raw = ROOT / cfg["data"]["raw_dir"]
    # Fall back to sample if raw is empty
    if not (raw / cfg["data"]["claims_file"]).exists():
        raw = ROOT / cfg["data"]["sample_dir"]

    production = pd.read_csv(raw / cfg["data"]["production_file"])
    claims = pd.read_csv(raw / cfg["data"]["claims_file"])
    odometer = pd.read_csv(raw / cfg["data"]["odometer_file"])

    for df in (production, claims, odometer):
        if "fcok_month" in df.columns:
            df["fcok_month"] = _to_period(df["fcok_month"])
    if "claim_month" in claims.columns:
        claims["claim_month"] = _to_period(claims["claim_month"])
    if "claim_month" in odometer.columns:
        odometer["claim_month"] = _to_period(odometer["claim_month"])

    return production, claims, odometer


def build_panel(cfg: dict) -> tuple[pd.DataFrame, dict]:
    production, claims, odometer = load_raw_tables(cfg)

    # Aggregate production to fcok x model (exposure base)
    prod_agg = (
        production.groupby(["fcok_month", "vehicle_model"], as_index=False)["production_volume"]
        .sum()
        .rename(columns={"production_volume": "cohort_production"})
    )

    keys = ["fcok_month", "claim_month", "vehicle_model", "region", "vehicle_age_months"]
    panel = claims.merge(
        odometer[keys + ["avg_odometer", "odometer_p50", "odometer_p90"]],
        on=keys,
        how="left",
    )
    panel = panel.merge(prod_agg, on=["fcok_month", "vehicle_model"], how="left")

    panel["exposure_vehicles"] = panel["production_volume"].fillna(panel["cohort_production"])
    panel["claims_per_1000"] = np.where(
        panel["exposure_vehicles"] > 0,
        panel["claim_count"] * 1000.0 / panel["exposure_vehicles"],
        0.0,
    )
    panel["claim_month_dt"] = pd.to_datetime(panel["claim_month"].astype(str))
    panel["fcok_month_dt"] = pd.to_datetime(panel["fcok_month"].astype(str))
    panel["month_of_year"] = panel["claim_month_dt"].dt.month
    panel["months_since_start"] = (
        (panel["claim_month_dt"].dt.year - panel["claim_month_dt"].dt.year.min()) * 12
        + (panel["claim_month_dt"].dt.month - panel["claim_month_dt"].dt.month.min())
    )

    # Rolling history within cohort (helps sequence models learn decay)
    panel = panel.sort_values(["vehicle_model", "region", "fcok_month", "vehicle_age_months"])
    gcols = ["vehicle_model", "region", "fcok_month"]
    panel["claim_count_lag1"] = panel.groupby(gcols)["claim_count"].shift(1).fillna(0)
    panel["claim_count_lag3"] = panel.groupby(gcols)["claim_count"].shift(3).fillna(0)
    panel["claim_count_roll3"] = (
        panel.groupby(gcols)["claim_count"].transform(lambda s: s.rolling(3, min_periods=1).mean())
    )
    panel["decay_ratio"] = np.where(
        panel["claim_count_lag1"] > 0,
        panel["claim_count"] / panel["claim_count_lag1"],
        1.0,
    )

    # Encode categoricals
    encoders: dict[str, LabelEncoder] = {}
    for col in cfg["features"]["categorical"]:
        le = LabelEncoder()
        panel[f"{col}_id"] = le.fit_transform(panel[col].astype(str))
        encoders[col] = le

    panel = panel.sort_values(["vehicle_model", "region", "fcok_month", "vehicle_age_months"]).reset_index(drop=True)
    return panel, encoders


def build_cohort_decay_curves(panel: pd.DataFrame) -> pd.DataFrame:
    """Average claim rate by vehicle age — the core 'how long claims go down' view."""
    curve = (
        panel.groupby(["vehicle_model", "vehicle_age_months"], as_index=False)
        .agg(
            claim_count=("claim_count", "sum"),
            exposure_vehicles=("exposure_vehicles", "sum"),
            avg_odometer=("avg_odometer", "mean"),
            claim_cost=("claim_cost", "sum"),
        )
    )
    curve["claims_per_1000"] = np.where(
        curve["exposure_vehicles"] > 0,
        curve["claim_count"] * 1000.0 / curve["exposure_vehicles"],
        0.0,
    )
    curve["cum_claims_per_1000"] = curve.groupby("vehicle_model")["claims_per_1000"].cumsum()
    # Months until rate falls below 20% of peak (simple longevity metric)
    return curve


def estimate_decay_horizon(curve: pd.DataFrame, threshold_frac: float = 0.2) -> pd.DataFrame:
    rows = []
    for model, g in curve.groupby("vehicle_model"):
        peak = g["claims_per_1000"].max()
        thresh = peak * threshold_frac
        below = g.loc[g["claims_per_1000"] <= thresh, "vehicle_age_months"]
        months_to_low = int(below.min()) if len(below) else int(g["vehicle_age_months"].max())
        rows.append(
            {
                "vehicle_model": model,
                "peak_claims_per_1000": round(float(peak), 3),
                "threshold_claims_per_1000": round(float(thresh), 3),
                "months_until_claims_low": months_to_low,
                "years_until_claims_low": round(months_to_low / 12.0, 2),
            }
        )
    return pd.DataFrame(rows)


def main(config_path: str | None = None) -> None:
    cfg = load_config(config_path)
    ensure_dirs(cfg)

    panel, encoders = build_panel(cfg)
    curves = build_cohort_decay_curves(panel)
    decay_summary = estimate_decay_horizon(curves)

    out = ROOT / cfg["data"]["processed_dir"]
    panel.to_parquet(out / "claims_panel.parquet", index=False)
    panel.to_csv(out / "claims_panel.csv", index=False)
    curves.to_csv(out / "claim_decay_curves.csv", index=False)
    decay_summary.to_csv(out / "decay_horizon_summary.csv", index=False)

    import joblib

    joblib.dump(encoders, out / "label_encoders.joblib")

    print(f"Panel shape: {panel.shape}")
    print("Decay horizon (claims fall to 20% of peak):")
    print(decay_summary.to_string(index=False))
    print(f"Saved processed data to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    main(args.config)
