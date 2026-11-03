"""Rebuilds data/sample from the downloads in data/cache.

    python scripts/make_sample.py
"""

from __future__ import annotations

import pathlib

from portfolio_performance.data import SAMPLE_DIR, build_dataset, save_sample


def main() -> None:
    dataset = build_dataset(pathlib.Path("data/cache"))
    save_sample(dataset, SAMPLE_DIR)
    print(f"Wrote {SAMPLE_DIR}: {dataset.monthly.shape[1]} return series, {len(dataset.panel)} fund rows from "
          f"{dataset.panel['quarter'].nunique()} WSIB reports, {0 if dataset.peers is None else len(dataset.peers)} peer funds")


if __name__ == "__main__":
    main()
