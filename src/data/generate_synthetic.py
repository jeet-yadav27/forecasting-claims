"""Generate realistic synthetic warranty data for development."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.helpers import ROOT, ensure_dirs, load_config, month_range, set_seed


def _weibull_hazard(age: np.ndarray, shape: float, scale: float) -> np.ndarray:
    """Claim intensity vs vehicle age (months). Peaks early, then decays."""
    age = np.maximum(age, 0.5)
    return (shape / scale) * (age / scale) ** (shape - 1.0) * np.exp(-((age / scale) ** shape))


def generate_production(cfg: dict, rng: np.random.Generator) -> pd.DataFrame:
    syn = cfg["synthetic"]
    months = month_range(syn["start_fcok"], syn["end_fcok"])
    rows = []
    for m_idx, fcok in enumerate(months):
        season = 1.0 + 0.12 * np.sin(2 * np.pi * (m_idx % 12) / 12)
        trend = 1.0 + 0.002 * m_idx
        for model in syn["models"]:
            model_scale = {"SEDAN-A": 1.1, "SUV-B": 1.3, "HATCH-C": 0.85, "TRUCK-D": 0.75}[model]
            for region in syn["regions"]:
                region_scale = {"NORTH": 1.05, "SOUTH": 0.95, "EAST": 1.0, "WEST": 1.0}[region]
                base = syn["base_monthly_production"] * model_scale * region_scale * season * trend
                volume = max(50, int(rng.normal(base / len(syn["regions"]), base * 0.08)))
                rows.append(
                    {
                        "fcok_month": fcok,
                        "vehicle_model": model,
                        "region": region,
                        "production_volume": volume,
                    }
                )
    return pd.DataFrame(rows)


def generate_claims_and_odometer(
    production: pd.DataFrame, cfg: dict, rng: np.random.Generator
) -> tuple[pd.DataFrame, pd.DataFrame]:
    syn = cfg["synthetic"]
    max_age = cfg["project"]["max_vehicle_age_months"]
    claim_months = month_range(syn["start_fcok"], syn["claim_end"])
    claim_index = {m: i for i, m in enumerate(claim_months)}

    # Model-specific reliability (lower shape/scale => more early claims)
    reliability = {
        "SEDAN-A": (1.35, 22.0, 0.018),
        "SUV-B": (1.20, 18.0, 0.024),
        "HATCH-C": (1.45, 26.0, 0.015),
        "TRUCK-D": (1.10, 16.0, 0.028),
    }
    region_mileage = {"NORTH": 1150, "SOUTH": 1400, "EAST": 1200, "WEST": 1300}

    claim_rows: list[dict] = []
    odo_rows: list[dict] = []

    for _, prod in production.iterrows():
        fcok = prod["fcok_month"]
        if fcok not in claim_index:
            continue
        start_i = claim_index[fcok]
        shape, scale, base_rate = reliability[prod["vehicle_model"]]
        miles_per_month = region_mileage[prod["region"]] * rng.uniform(0.85, 1.15)
        exposure = int(prod["production_volume"])

        for age in range(0, max_age + 1):
            cm_i = start_i + age
            if cm_i >= len(claim_months):
                break
            claim_month = claim_months[cm_i]
            hazard = _weibull_hazard(np.array([age + 1.0]), shape, scale)[0]
            # Early-life quality spike + long-tail decay
            intensity = base_rate * hazard * (1.4 if age <= 3 else 1.0)
            expected = exposure * intensity
            n_claims = int(rng.poisson(max(expected, 0.01)))

            avg_odo = miles_per_month * (age + 0.5)
            # Higher mileage slightly lifts claim risk
            mileage_lift = 1.0 + 0.15 * min(avg_odo / 60000.0, 1.5)
            n_claims = int(rng.poisson(max(expected * mileage_lift, 0.01)))

            total_cost = float(np.clip(rng.normal(syn["claim_cost_mean"], syn["claim_cost_std"]), 50, None) * n_claims)

            claim_rows.append(
                {
                    "fcok_month": fcok,
                    "claim_month": claim_month,
                    "vehicle_model": prod["vehicle_model"],
                    "region": prod["region"],
                    "vehicle_age_months": age,
                    "claim_count": n_claims,
                    "claim_cost": round(total_cost, 2),
                    "production_volume": exposure,
                }
            )

            odo_rows.append(
                {
                    "fcok_month": fcok,
                    "claim_month": claim_month,
                    "vehicle_model": prod["vehicle_model"],
                    "region": prod["region"],
                    "vehicle_age_months": age,
                    "avg_odometer": round(avg_odo * rng.uniform(0.92, 1.08), 1),
                    "odometer_p50": round(avg_odo * rng.uniform(0.88, 1.02), 1),
                    "odometer_p90": round(avg_odo * rng.uniform(1.15, 1.45), 1),
                    "sample_size": max(20, int(exposure * 0.05)),
                }
            )

    return pd.DataFrame(claim_rows), pd.DataFrame(odo_rows)


def main(config_path: str | None = None) -> None:
    cfg = load_config(config_path)
    set_seed(cfg["project"]["random_seed"])
    ensure_dirs(cfg)
    rng = np.random.default_rng(cfg["project"]["random_seed"])

    print("Generating production...")
    production = generate_production(cfg, rng)
    print("Generating claims + odometer...")
    claims, odometer = generate_claims_and_odometer(production, cfg, rng)

    out = ROOT / cfg["data"]["sample_dir"]
    production.to_csv(out / cfg["data"]["production_file"], index=False)
    claims.to_csv(out / cfg["data"]["claims_file"], index=False)
    odometer.to_csv(out / cfg["data"]["odometer_file"], index=False)

    # Also copy into raw/ so the pipeline has a default source
    raw = ROOT / cfg["data"]["raw_dir"]
    production.to_csv(raw / cfg["data"]["production_file"], index=False)
    claims.to_csv(raw / cfg["data"]["claims_file"], index=False)
    odometer.to_csv(raw / cfg["data"]["odometer_file"], index=False)

    print(f"Production rows: {len(production):,}")
    print(f"Claims rows:     {len(claims):,}")
    print(f"Odometer rows:   {len(odometer):,}")
    print(f"Saved to {out} and {raw}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic warranty data")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    main(args.config)
