"""Rebuilds data/sample from the downloads in data/cache, keeping the
sample's older quarters where the cache no longer has them.

    python scripts/make_sample.py [--cache data/cache]
"""

from __future__ import annotations

import argparse
import pathlib

from portfolio_performance.data import SAMPLE_DIR, build_dataset, save_sample


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", type=pathlib.Path, default=pathlib.Path("data/cache"))
    args = parser.parse_args(argv)
    dataset = build_dataset(args.cache)
    save_sample(dataset, SAMPLE_DIR)
    quarters = dataset.allocation["quarter"].nunique()
    print(f"Wrote {SAMPLE_DIR}: {quarters} quarterly reports, {dataset.monthly['month'].nunique()} month ends, "
          f"{len(dataset.daily)} days of index fund returns, {len(dataset.panel)} private equity fund rows from "
          f"{dataset.panel['quarter'].nunique()} reports, {0 if dataset.peers is None else len(dataset.peers)} peer funds")
    for note in dataset.notes:
        print(f"Note: {note}")


if __name__ == "__main__":
    main()
