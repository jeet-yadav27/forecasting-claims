"""Train deep learning warranty claim forecasting models."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

# Allow running as `python src/train.py` from project root
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.dataset import FEATURE_COLS, make_loaders, temporal_split
from src.models.architectures import build_model
from src.models.train_utils import evaluate, save_metrics, train_model
from src.utils.helpers import ROOT as PROJECT_ROOT
from src.utils.helpers import ensure_dirs, load_config, set_seed


def main(config_path: str | None = None, models: list[str] | None = None) -> None:
    cfg = load_config(config_path)
    set_seed(cfg["project"]["random_seed"])
    ensure_dirs(cfg)

    panel_path = PROJECT_ROOT / cfg["data"]["processed_dir"] / "claims_panel.parquet"
    if not panel_path.exists():
        panel_path = PROJECT_ROOT / cfg["data"]["processed_dir"] / "claims_panel.csv"
    panel = pd.read_parquet(panel_path) if panel_path.suffix == ".parquet" else pd.read_csv(panel_path)

    lookback = cfg["model"]["lookback"]
    horizon = cfg["project"]["horizon_months"]
    train_df, val_df, test_df = temporal_split(
        panel,
        cfg["model"]["train_ratio"],
        cfg["model"]["val_ratio"],
        min_ages=lookback + horizon,
    )
    batch_size = cfg["model"]["batch_size"]

    train_loader, val_loader, test_loader, train_ds = make_loaders(
        train_df, val_df, test_df, lookback, horizon, batch_size
    )
    print(f"Windows — train: {len(train_ds)}, val: {len(val_loader.dataset)}, test: {len(test_loader.dataset)}")

    models_dir = PROJECT_ROOT / cfg["outputs"]["models_dir"]
    joblib.dump(train_ds.scaler, models_dir / "feature_scaler.joblib")

    model_names = models or cfg["models_to_train"]
    leaderboard = []

    for name in model_names:
        print(f"\n===== Training {name.upper()} =====")
        model = build_model(name, len(FEATURE_COLS), lookback, horizon, cfg)
        ckpt = models_dir / f"{name}_best.pt"
        train_model(
            model,
            train_loader,
            val_loader,
            lr=cfg["model"]["learning_rate"],
            max_epochs=cfg["model"]["max_epochs"],
            patience=cfg["model"]["patience"],
            ckpt_path=ckpt,
        )
        test_metrics = evaluate(model, test_loader)
        test_metrics["model"] = name
        leaderboard.append(test_metrics)
        save_metrics(test_metrics, models_dir / f"{name}_test_metrics.json")
        print(f"Test {name}: MAE={test_metrics['mae']:.3f} RMSE={test_metrics['rmse']:.3f} sMAPE={test_metrics['smape']:.2f}%")

    board = pd.DataFrame(leaderboard).sort_values("mae")
    board.to_csv(models_dir / "leaderboard.csv", index=False)
    best = board.iloc[0]["model"]
    with open(models_dir / "best_model.txt", "w", encoding="utf-8") as f:
        f.write(str(best))
    print("\nLeaderboard:")
    print(board.to_string(index=False))
    print(f"Best model: {best}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--models", nargs="*", default=None, help="Subset e.g. lstm tcn")
    args = parser.parse_args()
    main(args.config, args.models)
