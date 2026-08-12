"""Training loop, metrics, and checkpointing."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.utils.helpers import device


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.abs(y_true) + np.abs(y_pred) + 1e-8
    return float(np.mean(2.0 * np.abs(y_pred - y_true) / denom) * 100)


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_pred - y_true)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_pred - y_true) ** 2)))


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module | None = None) -> dict:
    model.eval()
    dev = device()
    losses = []
    ys, preds = [], []
    if criterion is None:
        criterion = nn.PoissonNLLLoss(log_input=False, full=True)

    for x, y, _ in loader:
        x, y = x.to(dev), y.to(dev)
        pred = model(x)
        loss = criterion(pred, y)
        losses.append(loss.item())
        ys.append(y.cpu().numpy())
        preds.append(pred.cpu().numpy())

    if not ys:
        return {"loss": float("nan"), "mae": float("nan"), "rmse": float("nan"), "smape": float("nan")}
    y_true = np.concatenate(ys, axis=0).ravel()
    y_pred = np.concatenate(preds, axis=0).ravel()
    return {
        "loss": float(np.mean(losses)),
        "mae": mae(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "smape": smape(y_true, y_pred),
    }


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    lr: float,
    max_epochs: int,
    patience: int,
    ckpt_path: Path,
) -> dict:
    dev = device()
    model = model.to(dev)
    # Poisson NLL suits count-valued warranty claims
    criterion = nn.PoissonNLLLoss(log_input=False, full=True)
    optim = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optim, mode="min", factor=0.5, patience=3)

    best_val = float("inf")
    stale = 0
    history = {"train_loss": [], "val_loss": [], "val_mae": []}

    for epoch in range(1, max_epochs + 1):
        model.train()
        train_losses = []
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{max_epochs}", leave=False)
        for x, y, _ in pbar:
            x, y = x.to(dev), y.to(dev)
            optim.zero_grad()
            pred = model(x)
            loss = criterion(pred, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            train_losses.append(loss.item())
            pbar.set_postfix(loss=f"{np.mean(train_losses):.4f}")

        val_metrics = evaluate(model, val_loader, criterion)
        train_loss = float(np.mean(train_losses))
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_metrics["loss"])
        history["val_mae"].append(val_metrics["mae"])
        scheduler.step(val_metrics["loss"])

        print(
            f"Epoch {epoch:02d} | train {train_loss:.4f} | "
            f"val {val_metrics['loss']:.4f} | MAE {val_metrics['mae']:.3f} | "
            f"sMAPE {val_metrics['smape']:.2f}%"
        )

        if val_metrics["loss"] < best_val - 1e-5:
            best_val = val_metrics["loss"]
            stale = 0
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model_state": model.state_dict(), "val_metrics": val_metrics}, ckpt_path)
        else:
            stale += 1
            if stale >= patience:
                print(f"Early stopping at epoch {epoch}")
                break

    # Load best
    if ckpt_path.exists():
        blob = torch.load(ckpt_path, map_location=dev, weights_only=False)
        model.load_state_dict(blob["model_state"])
    return {"history": history, "best_val_loss": best_val}


def save_metrics(metrics: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
