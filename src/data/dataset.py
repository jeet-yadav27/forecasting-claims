"""Sequence datasets for deep learning warranty forecasting."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset


FEATURE_COLS = [
    "vehicle_age_months",
    "production_volume",
    "avg_odometer",
    "odometer_p50",
    "odometer_p90",
    "exposure_vehicles",
    "claims_per_1000",
    "month_of_year",
    "months_since_start",
    "claim_count_lag1",
    "claim_count_lag3",
    "claim_count_roll3",
    "decay_ratio",
    "vehicle_model_id",
    "region_id",
]

TARGET_COL = "claim_count"


@dataclass
class ScalerState:
    mean: np.ndarray
    std: np.ndarray

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / np.where(self.std < 1e-8, 1.0, self.std)

    def inverse_target(self, y: np.ndarray, target_idx: int = 0) -> np.ndarray:
        # target is not in feature scaler; kept for API symmetry
        return y


def fit_feature_scaler(df: pd.DataFrame, cols: list[str]) -> ScalerState:
    arr = df[cols].astype(float).values
    mean = np.nanmean(arr, axis=0)
    std = np.nanstd(arr, axis=0)
    return ScalerState(mean=mean, std=std)


class ClaimSequenceDataset(Dataset):
    """Sliding windows over (model, region, fcok) claim-age sequences."""

    def __init__(
        self,
        df: pd.DataFrame,
        lookback: int,
        horizon: int,
        feature_cols: list[str] | None = None,
        scaler: ScalerState | None = None,
        fit_scaler: bool = False,
    ):
        self.lookback = lookback
        self.horizon = horizon
        self.feature_cols = feature_cols or FEATURE_COLS
        self.samples: list[tuple[np.ndarray, np.ndarray, dict]] = []

        work = df.copy()
        for c in self.feature_cols + [TARGET_COL]:
            if c not in work.columns:
                raise KeyError(f"Missing column: {c}")
        work[self.feature_cols] = work[self.feature_cols].astype(float).fillna(0.0)

        if fit_scaler or scaler is None:
            self.scaler = fit_feature_scaler(work, self.feature_cols)
        else:
            self.scaler = scaler

        group_cols = ["vehicle_model", "region", "fcok_month"]
        for keys, g in work.groupby(group_cols, sort=False):
            g = g.sort_values("vehicle_age_months")
            feats = self.scaler.transform(g[self.feature_cols].values)
            target = g[TARGET_COL].astype(float).values
            ages = g["vehicle_age_months"].values
            n = len(g)
            if n < lookback + horizon:
                continue
            for i in range(0, n - lookback - horizon + 1):
                x = feats[i : i + lookback]
                y = target[i + lookback : i + lookback + horizon]
                meta = {
                    "vehicle_model": keys[0],
                    "region": keys[1],
                    "fcok_month": keys[2],
                    "start_age": int(ages[i + lookback]),
                }
                self.samples.append((x.astype(np.float32), y.astype(np.float32), meta))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        x, y, meta = self.samples[idx]
        return torch.from_numpy(x), torch.from_numpy(y), meta


def collate_batch(batch):
    xs, ys, metas = zip(*batch)
    return torch.stack(xs, 0), torch.stack(ys, 0), list(metas)


def make_loaders(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    lookback: int,
    horizon: int,
    batch_size: int,
) -> tuple[DataLoader, DataLoader, DataLoader, ClaimSequenceDataset]:
    train_ds = ClaimSequenceDataset(train_df, lookback, horizon, fit_scaler=True)
    val_ds = ClaimSequenceDataset(val_df, lookback, horizon, scaler=train_ds.scaler)
    test_ds = ClaimSequenceDataset(test_df, lookback, horizon, scaler=train_ds.scaler)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_batch)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_batch)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_batch)
    return train_loader, val_loader, test_loader, train_ds


def temporal_split(
    panel: pd.DataFrame,
    train_ratio: float,
    val_ratio: float,
    min_ages: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split by manufacture cohort (fcok_month).

    Only mature cohorts (enough age months for lookback+horizon windows)
    are used for val/test so loaders are never empty.
    """
    age_counts = panel.groupby("fcok_month")["vehicle_age_months"].max()
    if min_ages is None:
        min_ages = int(panel["vehicle_age_months"].max() * 0.4)
    mature = sorted(age_counts[age_counts >= min_ages].index.tolist())
    if len(mature) < 3:
        mature = sorted(age_counts.index.tolist())

    n = len(mature)
    t1 = max(1, int(n * train_ratio))
    t2 = max(t1 + 1, int(n * (train_ratio + val_ratio)))
    t2 = min(t2, n - 1) if n > 2 else min(t2, n)
    train_c = set(mature[:t1])
    val_c = set(mature[t1:t2])
    test_c = set(mature[t2:])
    if not val_c:
        val_c = {mature[min(t1, n - 1)]}
        train_c -= val_c
    if not test_c:
        test_c = {mature[-1]}
        val_c -= test_c
        train_c -= test_c

    train = panel[panel["fcok_month"].isin(train_c)].copy()
    val = panel[panel["fcok_month"].isin(val_c)].copy()
    test = panel[panel["fcok_month"].isin(test_c)].copy()
    return train, val, test
