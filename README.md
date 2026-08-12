# Automotive Warranty Claims Forecasting

Deep-learning pipeline to forecast **warranty claims for the next 12 months** and estimate **how long claims take to decline** after manufacture (`fcok_month`).

## What this answers

1. **Next-year outlook** — predicted claim counts by vehicle model / cohort  
2. **Claim decay** — how claims fall as vehicles age (months since `fcok_month`)  
3. **Longevity metric** — months/years until claim rate drops to ~20% of peak  

## Inputs (your real data schema)

| Table | Key columns |
|--------|-------------|
| Production | `fcok_month`, `vehicle_model`, `region`, `production_volume` |
| Claims | `fcok_month`, `claim_month`, `vehicle_model`, `region`, `vehicle_age_months`, `claim_count`, `claim_cost` |
| Odometer | `fcok_month`, `claim_month`, `vehicle_model`, `region`, `avg_odometer`, `odometer_p50`, `odometer_p90` |

Place CSVs in `data/raw/` using the filenames in `configs/config.yaml`.  
If raw data is missing, the pipeline can generate realistic **synthetic** data for development.

## Models

| Model | Role |
|--------|------|
| **LSTM** | Sequence model on claim-age windows |
| **GRU** | Faster recurrent baseline |
| **TCN** | Temporal CNN for long decay dependencies |
| **N-BEATS** | Interpretable deep residual forecaster |

Loss: **Poisson NLL** (claim counts). Metrics: MAE, RMSE, sMAPE.

## Quick start

```bash
cd "d:\Forecasting Claims"
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# Full pipeline (synthetic data + all models)
python -m src.run_pipeline

# Fast smoke test (LSTM only)
python -m src.run_pipeline --quick

# Use your own CSVs in data/raw/
python -m src.run_pipeline --skip-generate
```

### Step by step

```bash
python -m src.data.generate_synthetic
python -m src.data.preprocess
python -m src.train
python -m src.predict
```

## Project layout

```
configs/config.yaml          # horizon, features, model hyperparams
data/raw/                    # your production / claims / odometer CSVs
data/processed/              # panel + decay curves
src/data/                    # generate, preprocess, datasets
src/models/                  # LSTM, GRU, TCN, N-BEATS + training
src/train.py                 # train + leaderboard
src/predict.py               # 12m forecast + decay longevity
outputs/predictions/         # next_year_summary, claims_longevity_summary
outputs/figures/             # claim_decay_curves.png
```

## Claim decay idea

For each manufacture cohort (`fcok_month` × model):

- exposure = vehicles produced  
- claims tracked by **vehicle age (months)**  
- odometer features lift risk at higher mileage  
- models learn the **decline curve** and extrapolate the next 12 ages/months  

`outputs/predictions/claims_longevity_summary.csv` reports when average claims fall to 20% of the peak.

## Using your real data

1. Export monthly production by `fcok_month`  
2. Aggregate claims by `fcok_month`, `claim_month`, model (and region if available)  
3. Attach average / percentile odometer for the same keys  
4. Drop files into `data/raw/` and run with `--skip-generate`  
5. Tune `lookback`, `horizon_months`, and `max_vehicle_age_months` in `configs/config.yaml`

## Notebook

See `notebooks/01_eda_claim_decay.ipynb` for EDA of production, claims, odometer, and decay curves.
