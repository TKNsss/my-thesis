"""Train models and save their val/test forecasts to artifacts/predictions/.

Usage:
  python scripts/train.py baselines xgb
  python scripts/train.py cnn_lstm lstm hybrid
  python scripts/train.py all
"""
from __future__ import annotations

import sys

from taxi_demand.config import load_config
from taxi_demand.data.processed import load_processed
from taxi_demand.training import run as runner

ORDER = ["baselines", "xgb", "lstm", "cnn_lstm", "hybrid"]


def main(argv: list[str]) -> None:
    try:  # deep models register themselves when torch is available
        from taxi_demand.training import deep  # noqa: F401
    except ImportError as e:
        print(f"[warn] deep models unavailable: {e}")
    names = ORDER if (not argv or argv == ["all"]) else argv
    cfg, data = load_config(), None
    data = load_processed(cfg)
    for name in names:
        if name not in runner.TRAINERS:
            raise SystemExit(f"unknown model '{name}', choose from {list(runner.TRAINERS)}")
        runner.run(cfg, data, name)


if __name__ == "__main__":
    main(sys.argv[1:])
