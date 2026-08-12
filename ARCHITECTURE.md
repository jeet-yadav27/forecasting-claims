# Warranty Claims Forecasting — Full Architecture

Review document for the automotive warranty claims deep-learning project.

---

## 1. Purpose

Forecast **warranty claim volume for the next 12 months** and estimate **how long claims take to decline** after manufacture (`fcok_month`), using:

| Input | Role |
|--------|------|
| `fcok_month` | Manufacture / first-customer-OK cohort month |
| Production | Monthly exposure (vehicles produced) |
| Claims | Claim counts/costs by cohort age |
| Odometer | Mileage risk signal (`avg`, p50, p90) |

**Business questions answered**

1. How many claims are expected over the next year (by model / cohort)?
2. How does the claim rate decay as vehicles age?
3. After how many months/years do claims fall to ~20% of peak?

---

## 2. High-Level System Architecture

```text
┌──────────────────────────────────────────────────────────────────────────┐
│                         configs/config.yaml                              │
│         (horizon, features, model hyperparams, paths)                    │
└───────────────────────────────┬──────────────────────────────────────────┘
                                │
                                ▼
┌──────────────────────────────────────────────────────────────────────────┐
│                     src/run_pipeline.py (orchestrator)                   │
│  [1] generate → [2] preprocess → [3] train → [4] predict                 │
└───────┬──────────────┬──────────────┬──────────────────┬─────────────────┘
        │              │              │                  │
        ▼              ▼              ▼                  ▼
┌──────────────┐ ┌────────────┐ ┌─────────────┐ ┌──────────────────┐
│ generate_    │ │ preprocess │ │ train.py    │ │ predict.py       │
│ synthetic.py │ │ .py        │ │ + models/*  │ │ decay + 12m FC   │
└──────┬───────┘ └─────┬──────┘ └──────┬──────┘ └────────┬─────────┘
       │               │               │                  │
       ▼               ▼               ▼                  ▼
 data/raw|sample   data/processed  outputs/models   outputs/predictions
                                       │                  │
                                       └────────┬─────────┘
                                                ▼
                                       outputs/figures
```

---

## 3. Repository Layout

```text
Forecasting Claims/
├── README.md
├── ARCHITECTURE.md                 ← this document
├── requirements.txt
├── .gitignore
├── configs/
│   ├── config.yaml                 ← master configuration
│   └── _quick_config.yaml          ← auto-generated for --quick runs
├── data/
│   ├── raw/                        ← production, claims, odometer CSVs
│   ├── sample/                     ← copy of synthetic extracts
│   └── processed/                  ← panel + decay curves
├── notebooks/
│   └── 01_eda_claim_decay.ipynb
├── outputs/
│   ├── models/                     ← checkpoints, scaler, leaderboard
│   ├── predictions/                ← forecasts + longevity
│   └── figures/                    ← claim_decay_curves.png
└── src/
    ├── run_pipeline.py             ← end-to-end entrypoint
    ├── train.py                    ← multi-model training
    ├── predict.py                  ← inference + decay longevity
    ├── data/
    │   ├── generate_synthetic.py
    │   ├── preprocess.py
    │   └── dataset.py
    ├── models/
    │   ├── architectures.py        ← LSTM, GRU, TCN, N-BEATS
    │   └── train_utils.py          ← loop, metrics, checkpoints
    └── utils/
        └── helpers.py              ← config, seed, paths, device
```

---

## 4. End-to-End Data Flow

```text
Production CSV          Claims CSV            Odometer CSV
(fcok, model,           (fcok, claim_month,   (fcok, claim_month,
 region, volume)         model, region, age,   model, region, age,
                         count, cost)          odo stats)
        │                     │                      │
        └────────────┬────────┴──────────┬───────────┘
                     ▼                   ▼
              build_panel()        label encode
                     │
                     ▼
        claims_panel.parquet/csv
        (one row per fcok × claim_month × model × region × age)
                     │
                     ▼
        ClaimSequenceDataset
        sliding windows: lookback=12 → horizon=12
        group key: (vehicle_model, region, fcok_month)
                     │
                     ▼
        Deep models (Poisson NLL loss)
                     │
                     ├─► next_year_summary.csv
                     ├─► cohort_forecasts_12m.csv
                     ├─► claim_decay_actual_vs_forecast.csv
                     └─► claims_longevity_summary.csv
```

---

## 5. Domain Model (Warranty Triangles)

Warranty forecasting is framed as **cohort × age** triangles:

| Concept | Implementation |
|---------|----------------|
| Cohort | `fcok_month` × `vehicle_model` (× `region`) |
| Development / age | `vehicle_age_months` = months since manufacture |
| Calendar time | `claim_month` |
| Exposure | `production_volume` / `exposure_vehicles` |
| Intensity | `claims_per_1000` = claims × 1000 / exposure |
| Decay | claim intensity vs age (peaks early, then falls) |
| Longevity | months until rate ≤ 20% of peak |

Synthetic claim intensity uses a **Weibull-like hazard** by vehicle age, with model-specific reliability and a mileage uplift from odometer.

---

## 6. Data Layer

### 6.1 Raw schemas

**`production.csv`**

| Column | Type | Description |
|--------|------|-------------|
| `fcok_month` | YYYY-MM | Manufacture cohort |
| `vehicle_model` | str | e.g. SEDAN-A |
| `region` | str | NORTH/SOUTH/EAST/WEST |
| `production_volume` | int | Units produced |

**`claims.csv`**

| Column | Type | Description |
|--------|------|-------------|
| `fcok_month` | YYYY-MM | Manufacture cohort |
| `claim_month` | YYYY-MM | When claim occurred |
| `vehicle_model` | str | Model |
| `region` | str | Region |
| `vehicle_age_months` | int | Age at claim |
| `claim_count` | int | **Target** |
| `claim_cost` | float | Total cost |
| `production_volume` | int | Cohort exposure |

**`odometer.csv`**

| Column | Type | Description |
|--------|------|-------------|
| `fcok_month`, `claim_month`, `vehicle_model`, `region`, `vehicle_age_months` | keys | Join keys |
| `avg_odometer`, `odometer_p50`, `odometer_p90` | float | Mileage stats |
| `sample_size` | int | Supporting count |

### 6.2 Module: `generate_synthetic.py`

- Builds realistic synthetic production (seasonality + trend).
- Simulates claims with early-life spike and long-tail decay.
- Writes to both `data/sample/` and `data/raw/`.

### 6.3 Module: `preprocess.py`

Responsibilities:

1. Load raw (fallback to sample if raw missing).
2. Join claims + odometer + production aggregates.
3. Engineer features:
   - `claims_per_1000`, `exposure_vehicles`
   - `month_of_year`, `months_since_start`
   - lags: `claim_count_lag1`, `claim_count_lag3`
   - `claim_count_roll3`, `decay_ratio`
   - categorical IDs: `vehicle_model_id`, `region_id`
4. Build empirical decay curves and longevity summary.
5. Persist:
   - `claims_panel.parquet` / `.csv`
   - `claim_decay_curves.csv`
   - `decay_horizon_summary.csv`
   - `label_encoders.joblib`

### 6.4 Module: `dataset.py`

| Component | Role |
|-----------|------|
| `FEATURE_COLS` | 15 model input features |
| `TARGET_COL` | `claim_count` |
| `ScalerState` | z-score mean/std for features |
| `ClaimSequenceDataset` | sliding windows per (model, region, fcok) |
| `temporal_split` | cohort split on mature `fcok_month`s |
| `make_loaders` | train/val/test DataLoaders |

**Sequence shape**

- Input `X`: `(batch, lookback=12, n_features=15)`
- Target `y`: `(batch, horizon=12)` future claim counts
- Output activation: `softplus` (non-negative counts)

**Train/val/test split**

- Split by **manufacture cohort** (`fcok_month`), not calendar claim month.
- Only **mature cohorts** (enough age months for lookback + horizon) enter val/test.
- Default ratios: 70% / 15% / 15%.

---

## 7. Model Layer

Defined in `src/models/architectures.py`, selected via `build_model(name, ...)`.

### 7.1 Shared design choices

| Choice | Reason |
|--------|--------|
| Multivariate sequence input | Age, exposure, odometer, lags, seasonality |
| Multi-step output (12) | Next-year horizon in one forward pass |
| `softplus` head | Claims ≥ 0 |
| Poisson NLL loss | Count-valued target |
| Early stopping on val loss | Prevent overfitting |
| Grad clip = 1.0 | Training stability |

### 7.2 Architectures

```text
LSTM / GRU
  X (B,T,F) → RNN → last hidden → MLP → softplus → ŷ (B,H)

TCN
  X (B,T,F) → Conv1d blocks (dilations 1,2,4,...) → last step → Linear → softplus → ŷ

N-BEATS
  X (B,T,F) → mix to univariate series → stacked backcast/forecast blocks → softplus → ŷ
```

| Model | Class | Strength for this problem |
|-------|--------|---------------------------|
| LSTM | `LSTMForecaster` | Learns sequential claim-age dynamics |
| GRU | `GRUForecaster` | Lighter recurrent baseline |
| TCN | `TCNForecaster` | Long-range decay via dilated convolutions |
| N-BEATS | `NBeatsForecaster` | Residual deep forecasting on claim series |

Default hyperparams (`config.yaml`):

- `hidden_size`: 128  
- `num_layers`: 2 (TCN uses ≥ 3 temporal blocks)  
- `dropout`: 0.2  
- `lr`: 1e-3 · `batch_size`: 64 · `max_epochs`: 40 · `patience`: 8  

### 7.3 Training (`train.py` + `train_utils.py`)

```text
for each model in [lstm, gru, tcn, nbeats]:
    train with Adam + ReduceLROnPlateau
    checkpoint best val loss → outputs/models/{name}_best.pt
    evaluate test → {name}_test_metrics.json
write leaderboard.csv + best_model.txt
save feature_scaler.joblib
```

**Metrics:** MAE, RMSE, sMAPE, Poisson NLL (loss).

---

## 8. Inference & Claim-Decay Analytics

Module: `src/predict.py`

### 8.1 Cohort 12-month forecast

For each `(vehicle_model, region, fcok_month)`:

1. Take last `lookback` ages.
2. Scale features with training scaler.
3. Predict next 12 claim counts.
4. Write `cohort_forecasts_12m.csv`.

### 8.2 Next-year rollup

Aggregate predicted claims by `vehicle_model` → `next_year_summary.csv`.

### 8.3 Decay curve (actual vs forecast)

Combine historical mean claims-by-age with forecasted ages →  
`claim_decay_actual_vs_forecast.csv` + figure `claim_decay_curves.png`.

### 8.4 Longevity metric

For each model, find first age where average claims ≤ **20% of peak** →  
`claims_longevity_summary.csv` (`months_until_claims_low`, `years_until_claims_low`).

---

## 9. Pipeline Orchestration

Entrypoint: `python -m src.run_pipeline`

| Flag | Behavior |
|------|----------|
| (default) | Generate synthetic → preprocess → train all models → predict |
| `--skip-generate` | Use existing `data/raw` CSVs |
| `--quick` | LSTM only, 5 epochs (writes `_quick_config.yaml`) |
| `--models lstm tcn` | Train a subset |
| `--config path` | Alternate YAML |

**Step map**

| Step | Module | Output |
|------|--------|--------|
| 1 | `generate_synthetic` | raw + sample CSVs |
| 2 | `preprocess` | processed panel + decay tables |
| 3 | `train` | checkpoints + leaderboard |
| 4 | `predict` | forecasts, longevity, figure |

Individual steps can also be run:

```bash
python -m src.data.generate_synthetic
python -m src.data.preprocess
python -m src.train
python -m src.predict
```

---

## 10. Configuration Architecture

Single source of truth: `configs/config.yaml`

| Section | Controls |
|---------|----------|
| `project` | name, horizon (12), max age (60), seed |
| `data` | directory/file names |
| `synthetic` | date range, models, regions, base production |
| `features` | target, keys, categorical/numeric lists |
| `model` | lookback, batch, epochs, LR, split ratios |
| `models_to_train` | lstm / gru / tcn / nbeats |
| `outputs` | figures / models / predictions dirs |

---

## 11. Feature Architecture (Model Inputs)

| Feature | Source | Why it matters |
|---------|--------|----------------|
| `vehicle_age_months` | derived | Primary decay axis |
| `production_volume` / `exposure_vehicles` | production | Scale of risk |
| `avg_odometer`, `odometer_p50`, `odometer_p90` | odometer | Mileage-driven failure risk |
| `claims_per_1000` | derived | Normalized intensity |
| `month_of_year`, `months_since_start` | calendar | Seasonality / trend |
| `claim_count_lag1/3`, `claim_count_roll3` | lags | Short-term claim momentum |
| `decay_ratio` | lag ratio | Local decline signal |
| `vehicle_model_id`, `region_id` | encoded | Heterogeneity across fleet |

**Target:** `claim_count`

---

## 12. Outputs Contract

### Models (`outputs/models/`)

| File | Content |
|------|---------|
| `{model}_best.pt` | Best checkpoint + val metrics |
| `{model}_test_metrics.json` | Test MAE/RMSE/sMAPE |
| `leaderboard.csv` | Cross-model comparison |
| `best_model.txt` | Winner used by predict |
| `feature_scaler.joblib` | Train-time feature scaler |

### Predictions (`outputs/predictions/`)

| File | Content |
|------|---------|
| `cohort_forecasts_12m.csv` | Per-cohort age-ahead predictions |
| `next_year_summary.csv` | Model-level next-year totals |
| `claim_decay_actual_vs_forecast.csv` | Age curves (actual + forecast) |
| `claims_longevity_summary.csv` | Months/years until claims are “low” |

### Figures

| File | Content |
|------|---------|
| `claim_decay_curves.png` | 2×2 decay plots by vehicle model |

---

## 13. Technology Stack

| Layer | Libraries |
|-------|-----------|
| Data | pandas, numpy, pyarrow |
| ML utils | scikit-learn (LabelEncoder), joblib |
| Deep learning | PyTorch |
| Config | PyYAML |
| Viz / EDA | matplotlib, seaborn, Jupyter |
| Orchestration | argparse CLI modules |

Runtime: Python 3.x virtualenv (`.venv`), CPU by default (`cuda` if available via `helpers.device()`).

---

## 14. Design Decisions & Trade-offs

| Decision | Rationale | Trade-off |
|----------|-----------|-----------|
| Cohort-age panel (not pure calendar TS) | Matches warranty actuarial structure | Needs mature cohorts for sequences |
| Split by `fcok_month` | Avoids breaking age trajectories | Newest immature cohorts excluded from val/test windows |
| Poisson loss | Natural for counts | Sensitive if overdispersion is strong |
| Softplus multi-horizon head | One-shot 12-month forecast | Error accumulates vs recursive 1-step |
| Synthetic data bootstrap | Enables full pipeline without OEM extracts | Must be replaced for production accuracy |
| Four DL families | Compare inductive biases | Longer full training time |

---

## 15. Extension Points (for review / next phase)

1. **Real data adapters** — map OEM extracts into the three raw schemas.  
2. **Hierarchical forecasting** — company → model → region → part/system.  
3. **Cost forecasting** — second head for `claim_cost` / severity.  
4. **Uncertainty** — prediction intervals (quantile heads / MC dropout).  
5. **Stronger baselines** — Classical chain-ladder / GLM vs DL leaderboard.  
6. **Serving** — batch scoring job or FastAPI for monthly refresh.  
7. **MLOps** — experiment tracking (MLflow), scheduled retraining.

---

## 16. Runtime Sequence Diagram

```text
User
  │
  │  python -m src.run_pipeline [--quick] [--skip-generate]
  ▼
run_pipeline
  │
  ├─► generate_synthetic  (optional)
  │       └─► data/raw/*.csv
  │
  ├─► preprocess
  │       └─► data/processed/claims_panel.*
  │
  ├─► train
  │       ├─► temporal_split (mature cohorts)
  │       ├─► ClaimSequenceDataset + DataLoader
  │       ├─► build_model × N
  │       └─► outputs/models/*
  │
  └─► predict
          ├─► load best_model + scaler
          ├─► 12-month cohort forecasts
          ├─► longevity (20% of peak)
          └─► outputs/predictions/* + figures/*
```

---

## 17. Quick Reference Commands

```bash
cd "d:\Forecasting Claims"
.\.venv\Scripts\activate

# Full pipeline (synthetic + all DL models)
python -m src.run_pipeline

# Fast review run
python -m src.run_pipeline --quick

# Your real CSVs in data/raw/
python -m src.run_pipeline --skip-generate
```

---

*Generated for architecture review of the Forecasting Claims project.*
