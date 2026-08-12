"""End-to-end pipeline: synthetic data -> features -> train -> forecast."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.generate_synthetic import main as gen_main
from src.data.preprocess import main as prep_main
from src.predict import main as predict_main
from src.train import main as train_main


def main() -> None:
    parser = argparse.ArgumentParser(description="Warranty claims forecasting pipeline")
    parser.add_argument("--config", default=None)
    parser.add_argument("--skip-generate", action="store_true", help="Use existing raw data")
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--quick", action="store_true", help="Train only LSTM for a fast smoke run")
    args = parser.parse_args()

    if not args.skip_generate:
        print("\n[1/4] Generating synthetic warranty data...")
        gen_main(args.config)
    else:
        print("\n[1/4] Skipping data generation")

    print("\n[2/4] Building claim-decay panel features...")
    prep_main(args.config)

    models = ["lstm"] if args.quick else args.models
    if args.quick:
        # Faster smoke run: fewer epochs via a temporary config override
        import yaml
        from src.utils.helpers import load_config, ROOT as PROJECT_ROOT

        cfg = load_config(args.config)
        cfg["model"]["max_epochs"] = 5
        cfg["model"]["patience"] = 3
        cfg["models_to_train"] = ["lstm"]
        quick_cfg = PROJECT_ROOT / "configs" / "_quick_config.yaml"
        with open(quick_cfg, "w", encoding="utf-8") as f:
            yaml.dump(cfg, f)
        args.config = str(quick_cfg)

    print("\n[3/4] Training deep learning models...")
    train_main(args.config, models)

    print("\n[4/4] Forecasting next year + claim decay...")
    predict_main(args.config)

    print("\nPipeline complete.")


if __name__ == "__main__":
    main()
