"""Deep learning architectures for warranty claim sequence forecasting."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LSTMForecaster(nn.Module):
    def __init__(self, n_features: int, horizon: int, hidden_size: int = 128, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, horizon),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return F.softplus(self.head(out[:, -1, :]))


class GRUForecaster(nn.Module):
    def __init__(self, n_features: int, horizon: int, hidden_size: int = 128, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.gru = nn.GRU(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, horizon),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        return F.softplus(self.head(out[:, -1, :]))


class TemporalBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, padding=padding, dilation=dilation)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, padding=padding, dilation=dilation)
        self.dropout = nn.Dropout(dropout)
        self.downsample = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else None
        self.relu = nn.ReLU()
        self.padding = padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        out = self.conv1(x)
        out = out[:, :, : -self.padding] if self.padding > 0 else out
        out = self.relu(out)
        out = self.dropout(out)
        out = self.conv2(out)
        out = out[:, :, : -self.padding] if self.padding > 0 else out
        out = self.relu(out)
        out = self.dropout(out)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)


class TCNForecaster(nn.Module):
    """Temporal Convolutional Network — strong for long claim-decay dependencies."""

    def __init__(
        self,
        n_features: int,
        horizon: int,
        hidden_size: int = 128,
        num_layers: int = 4,
        kernel_size: int = 3,
        dropout: float = 0.2,
    ):
        super().__init__()
        layers = []
        for i in range(num_layers):
            in_ch = n_features if i == 0 else hidden_size
            dilation = 2**i
            layers.append(TemporalBlock(in_ch, hidden_size, kernel_size, dilation, dropout))
        self.network = nn.Sequential(*layers)
        self.head = nn.Linear(hidden_size, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, T, F) -> (B, F, T)
        h = self.network(x.transpose(1, 2))
        return F.softplus(self.head(h[:, :, -1]))


class NBeatsBlock(nn.Module):
    def __init__(self, lookback: int, horizon: int, hidden_size: int = 128, theta_size: int | None = None):
        super().__init__()
        theta_size = theta_size or (lookback + horizon)
        self.fc = nn.Sequential(
            nn.Linear(lookback, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, theta_size),
        )
        self.lookback = lookback
        self.horizon = horizon

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        theta = self.fc(x)
        backcast = theta[:, : self.lookback]
        forecast = theta[:, -self.horizon :]
        return backcast, forecast


class NBeatsForecaster(nn.Module):
    """
    N-BEATS on claim counts.
    Uses target history (last channel approximated via claim-related feature index)
    plus a projection from multivariate window to univariate series.
    """

    def __init__(
        self,
        n_features: int,
        lookback: int,
        horizon: int,
        hidden_size: int = 128,
        num_blocks: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.lookback = lookback
        self.horizon = horizon
        self.input_proj = nn.Sequential(
            nn.Linear(n_features, 1),
            nn.Flatten(start_dim=1),  # (B, T)
        )
        # Flatten path: project each timestep then take claim-proxy series
        self.mix = nn.Linear(n_features, 1)
        self.blocks = nn.ModuleList(
            [NBeatsBlock(lookback, horizon, hidden_size) for _ in range(num_blocks)]
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F) -> univariate series (B, T)
        series = self.mix(x).squeeze(-1)
        series = self.dropout(series)
        residual = series
        forecast = torch.zeros(x.size(0), self.horizon, device=x.device)
        for block in self.blocks:
            backcast, block_forecast = block(residual)
            residual = residual - backcast
            forecast = forecast + block_forecast
        return F.softplus(forecast)


def build_model(name: str, n_features: int, lookback: int, horizon: int, cfg: dict) -> nn.Module:
    hidden = cfg["model"]["hidden_size"]
    layers = cfg["model"]["num_layers"]
    dropout = cfg["model"]["dropout"]
    name = name.lower()
    if name == "lstm":
        return LSTMForecaster(n_features, horizon, hidden, layers, dropout)
    if name == "gru":
        return GRUForecaster(n_features, horizon, hidden, layers, dropout)
    if name == "tcn":
        return TCNForecaster(n_features, horizon, hidden, num_layers=max(3, layers + 1), dropout=dropout)
    if name == "nbeats":
        return NBeatsForecaster(n_features, lookback, horizon, hidden, num_blocks=4, dropout=dropout)
    raise ValueError(f"Unknown model: {name}")
