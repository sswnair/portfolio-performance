"""Command line interface.

    portfolio-performance download          fetch every source into data/cache
    portfolio-performance run --sample      write the review from data/sample
    portfolio-performance run               write it from the downloads in data/cache
"""

from __future__ import annotations

import argparse
import pathlib
import sys

from . import __version__

EXIT_OK, EXIT_ERROR = 0, 1


def cmd_download(args) -> int:
    from .sources import download_all

    download_all(args.cache, refresh=args.refresh)
    return EXIT_OK


def cmd_run(args) -> int:
    from . import data, pipeline
    from .report import pct, summary, usd_bn, write_outputs

    dataset = data.load_sample(args.sample_dir) if args.sample else data.build_dataset(args.cache)
    review = pipeline.run(dataset)
    path = write_outputs(review, args.out)
    s = summary(review)
    r, e, pe = s["returns"], s["estimate"], s["private_equity"]
    print(f"Quarterly review to {s['as_of']}, estimate to {e['date']}.")
    print(f"Last year: fund {pct(r['fund']['1y'], 2)}, passive benchmark {pct(r['passive']['1y'], 2)}, "
          f"IVA benchmark {pct(r['iva']['1y'], 2)}.")
    print(f"Estimated value on {e['date']}: {usd_bn(e['value'])}, {pct(e['change'], 2, sign=True)} since {e['base']} "
          f"(an estimate; private markets held at their last values).")
    print(f"Private equity: {pct(pe['weight'])} of the fund, target {pct(pe['target'], 0)}; "
          f"PME {pe['pme']:.2f} from {pe['pme_start']} to {pe['pme_end']}.")
    for note in review.notes:
        print(f"Note: {note}")
    print(f"Report: {path}")
    return EXIT_OK


def main(argv=None) -> int:
    from .data import SAMPLE_DIR

    parser = argparse.ArgumentParser(prog="portfolio-performance", description=__doc__.splitlines()[0])
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    cache_help = "where raw downloads are kept (default data/cache)"

    dl = sub.add_parser("download", help="download every source into the cache")
    dl.add_argument("--cache", type=pathlib.Path, default=pathlib.Path("data/cache"), help=cache_help)
    dl.add_argument("--refresh", action="store_true", help="download again even if the files are cached")
    dl.set_defaults(func=cmd_download)

    rn = sub.add_parser("run", help="write the review")
    rn.add_argument("--sample", action="store_true", help="use data/sample and no network")
    rn.add_argument("--sample-dir", type=pathlib.Path, default=SAMPLE_DIR, help=argparse.SUPPRESS)
    rn.add_argument("--cache", type=pathlib.Path, default=pathlib.Path("data/cache"), help=cache_help)
    rn.add_argument("--out", type=pathlib.Path, default=pathlib.Path("output"), help="where the report and CSV files go (default output)")
    rn.set_defaults(func=cmd_run)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, RuntimeError, OSError) as err:
        print(f"Error: {err}", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
