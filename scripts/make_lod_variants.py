"""Processed observations with alternative detection limits (sensitivity analysis).

The primary analysis estimates the detection limit of each (source, organism) pair as its
smallest detected count, an upper bound of the true limit (``curation.flag_censoring``).
This script writes two variants next to ``data/processed/cheese/``:

- ``cheese_lod_minus05``: every estimated limit lowered by 0.5 log;
- ``cheese_lod_plating``: every estimated limit lowered to the nearest standard plating
  limit at or below it (10, 30, 100 or 300 CFU/g, i.e. 1.0, 1.48, 2.0 or 2.48 log);
  limits below 1.0 log are kept.

Censored rows take the new limit as their value. Run the experiments on a variant with
``run_experiments.py --processed data/processed/cheese_lod_minus05 --baseline none``.

Example (from the repository root):
    python scripts/make_lod_variants.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PLATING_LIMITS = np.array([1.0, np.log10(30), 2.0, np.log10(300)])


def lower_by(limit: np.ndarray, step: float = 0.5) -> np.ndarray:
    return limit - step


def to_plating(limit: np.ndarray) -> np.ndarray:
    """Largest standard plating limit at or below each limit; limits below 1 log unchanged."""
    out = limit.copy()
    for i, value in enumerate(limit):
        below = PLATING_LIMITS[PLATING_LIMITS <= value + 1e-6]
        if below.size:
            out[i] = below.max()
    return out


VARIANTS = {"cheese_lod_minus05": lower_by, "cheese_lod_plating": to_plating}


def apply(observations: pd.DataFrame, transform) -> pd.DataFrame:
    data = observations.copy()
    data["detection_limit"] = transform(data["detection_limit"].to_numpy(dtype=float))
    censored = data["censored"].astype(bool)
    data.loc[censored, "log_count"] = data.loc[censored, "detection_limit"]
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--processed", type=Path, default=ROOT / "data/processed/cheese")
    args = parser.parse_args()
    for name, transform in VARIANTS.items():
        out = args.processed.parent / name
        out.mkdir(parents=True, exist_ok=True)
        for path in sorted(args.processed.glob("observations_*.csv")):
            apply(pd.read_csv(path), transform).to_csv(out / path.name, index=False)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
