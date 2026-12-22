"""Write the figures as standalone SVG files, from a run's output.

    portfolio-performance run                          writes output/
    python scripts/make_figures.py                     reads output/, writes docs/*.svg
    python scripts/make_figures.py --run X --out Y     reads X, writes to Y

Three figures: the daily estimate since the latest quarterly report, where
the return against the passive benchmark came from, and private equity's
share of the fund against its policy target. They use plain colors and no
scripts, so they show the same anywhere an image does, the README on GitHub
included.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from portfolio_performance.charts import ticks  # noqa: E402
from portfolio_performance.report import day  # noqa: E402

WIDTH = 808
BLUE, ORANGE, GRAY, INK, MUTED, GRID, BAND = "#2a78d6", "#eb6834", "#9a998f", "#0b0b0b", "#52514e", "#ecebe7", "#dfeaf7"
STYLE = f"""<style>
text {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif; }}
.title {{ font-size: 15px; font-weight: 600; fill: {INK}; }}
.legend-text {{ font-size: 13px; fill: {MUTED}; }}
.chart text {{ font-size: 12px; }}
.chart .axis {{ fill: {MUTED}; }}
.chart .value {{ fill: {INK}; }}
.chart .grid {{ stroke: {GRID}; stroke-width: 1; }}
.chart .base {{ stroke: #c9c5b9; stroke-width: 1; }}
</style>"""
EFFECTS = (
    ("policy", "Policy mix"),
    ("allocation", "Weights away from target"),
    ("selection", "Returns within each class"),
    ("overlay", "Cash overlay"),
    ("other", "Other"),
)
NUMBERS = {4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve"}


def minus(text: str) -> str:
    return text.replace("-", "\u2212")


def bn(value: float) -> str:
    return f"${value / 1e9:,.1f}bn"


def page(title: str, legend: list[tuple[str, str, str]], chart: str, chart_height: int) -> str:
    """The frame every figure shares: a title, a legend row and the chart below them."""
    height = 76 + chart_height + 20
    label = html.escape(title, quote=True)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" viewBox="0 0 {WIDTH} {height}" role="img" aria-label="{label}">',
        STYLE,
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="24" y="38" class="title">{html.escape(title)}</text>',
    ]
    x = 24.0
    for kind, color, text in legend:
        if kind == "box":
            parts.append(f'<rect x="{x:.1f}" y="57" width="12" height="12" rx="3" fill="{color}"/>')
            x += 18
        elif kind == "dot":
            parts.append(f'<circle cx="{x + 6:.1f}" cy="63" r="4" fill="{color}" stroke="#ffffff" stroke-width="2"/>')
            x += 18
        else:
            dash = ' stroke-dasharray="4 3"' if kind == "dash" else ""
            parts.append(f'<line x1="{x:.1f}" x2="{x + 18:.1f}" y1="63" y2="63" stroke="{color}" stroke-width="2.5"{dash}/>')
            x += 24
        parts.append(f'<text x="{x:.1f}" y="67" class="legend-text">{html.escape(text)}</text>')
        x += 6.9 * len(text) + 22
    parts.append(f'<svg x="24" y="76" width="760" height="{chart_height}" viewBox="0 0 760 {chart_height}" class="chart" overflow="visible">')
    parts.append(chart)
    parts.append("</svg></svg>")
    return "\n".join(parts) + "\n"


def estimate_figure(summary: dict, daily: pd.Series, months: pd.DataFrame) -> str:
    """The estimated value each trading day since the latest report, with
    WSIB's own month-end totals for the same days."""
    est = summary["estimate"]
    base = pd.Timestamp(est["base"])
    path = pd.concat([pd.Series([est["base_value"]], index=[base]), daily[daily.index > base]])
    month_ends = {}
    for month, value in months.loc[months.index > base, "reported"].items():
        on_or_before = path.index[path.index <= month]
        if len(on_or_before) and (month - on_or_before[-1]).days < 5:
            month_ends[path.index.get_loc(on_or_before[-1])] = float(value)

    height, left, right, top, bottom = 300, 64, 84, 10, 32
    values = [*path.tolist(), *month_ends.values()]
    lo, hi = min(values), max(values)
    pad = (hi - lo) * 0.1 or 1e9
    lo, hi = lo - pad, hi + pad
    plot_w, plot_h, n = 760 - left - right, height - top - bottom, len(path)

    def x(i):
        return left + plot_w * i / max(n - 1, 1)

    def y(v):
        return top + plot_h * (1 - (v - lo) / (hi - lo))

    parts = []
    for t in ticks(lo / 1e9, hi / 1e9):
        parts.append(f'<line x1="{left}" x2="{left + plot_w}" y1="{y(t * 1e9):.1f}" y2="{y(t * 1e9):.1f}" class="grid"/>')
        parts.append(f'<text x="{left - 8}" y="{y(t * 1e9) + 4:.1f}" class="axis" text-anchor="end">${t:,.0f}bn</text>')
    last_label = -1e9
    for i, d in enumerate(path.index):
        if (i == 0 or d.month != path.index[i - 1].month) and x(i) - last_label > 60:
            label = f"{d:%b} {d.day}" if i == 0 else f"{d:%b}"
            parts.append(f'<text x="{x(i):.1f}" y="{height - 8}" class="axis" text-anchor="middle">{label}</text>')
            last_label = x(i)
    reported = est["base_value"]
    parts.append(f'<line x1="{left}" x2="{left + plot_w}" y1="{y(reported):.1f}" y2="{y(reported):.1f}" stroke="{GRAY}" stroke-width="1.5" stroke-dasharray="4 3"/>')
    points = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(path))
    parts.append(f'<polyline points="{points}" fill="none" stroke="{BLUE}" stroke-width="2" stroke-linejoin="round"/>')
    for i, v in month_ends.items():
        parts.append(f'<circle cx="{x(i):.1f}" cy="{y(v):.1f}" r="4" fill="{ORANGE}" stroke="#ffffff" stroke-width="2"/>')
    last = float(path.iloc[-1])
    parts.append(f'<circle cx="{x(n - 1):.1f}" cy="{y(last):.1f}" r="4" fill="{BLUE}" stroke="#ffffff" stroke-width="2"/>')
    parts.append(f'<text x="{x(n - 1) + 8:.1f}" y="{y(last) + 4:.1f}" class="value">{bn(last)}</text>')
    title = f"The CTF's estimated value each weekday since {day(base)}, with private markets held flat"
    legend = [("line", BLUE, "Estimate"), ("dot", ORANGE, "WSIB's month-end total"), ("dash", GRAY, f"Reported for {day(base)}")]
    if not month_ends:
        legend.pop(1)
    return page(title, legend, "\n".join(parts), height)


def attribution_figure(summary: dict, windows: pd.DataFrame) -> str:
    """The return against the passive benchmark split by source, over the
    last four quarters and over every quarter with an attribution."""
    left, right, row_h, top = 190, 56, 18, 6
    rows = [*EFFECTS, ("excess", "Fund less passive")]
    data = windows.copy()
    data.loc["excess"] = data.loc["fund"] - data.loc["passive"]
    year, every = data["year"] * 100, data["all"] * 100
    values = [v for key, _ in rows for v in (year[key], every[key])]
    lo, hi = min(0.0, *values), max(0.0, *values)
    pad = (hi - lo) * 0.1 or 0.5
    lo, hi = lo - pad, hi + pad
    plot_w = 760 - left - right
    group = 2 * row_h + 12
    height = top + len(rows) * group + 8 + 26

    def x(v):
        return left + plot_w * (v - lo) / (hi - lo)

    parts = []
    for t in ticks(lo, hi, 6):
        parts.append(f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top}" y2="{height - 22}" class="grid"/>')
        parts.append(f'<text x="{x(t):.1f}" y="{height - 6}" class="axis" text-anchor="middle">{minus(f"{t:+g}" if t else "0")}</text>')
    for g, (key, label) in enumerate(rows):
        y0 = top + g * group + (8 if key == "excess" else 0)
        if key == "excess":
            parts.append(f'<line x1="0" x2="{left + plot_w}" y1="{y0 - 6:.1f}" y2="{y0 - 6:.1f}" class="base"/>')
        parts.append(f'<text x="{left - 10}" y="{y0 + row_h + 3:.1f}" class="axis" text-anchor="end">{html.escape(label)}</text>')
        for k, (value, color) in enumerate(((year[key], BLUE), (every[key], ORANGE))):
            yy = y0 + k * row_h + 2
            x0, x1 = sorted((x(0), x(value)))
            parts.append(f'<rect x="{x0:.1f}" y="{yy}" width="{max(x1 - x0, 1):.1f}" height="{row_h - 4}" rx="3" fill="{color}"/>')
            tx, anchor = (x1 + 5, "start") if value >= 0 else (x0 - 5, "end")
            parts.append(f'<text x="{tx:.1f}" y="{yy + row_h / 2 + 2:.1f}" class="value" text-anchor="{anchor}">{minus(f"{value:+.1f}")}</text>')
    parts.append(f'<line x1="{x(0):.1f}" x2="{x(0):.1f}" y1="{top}" y2="{height - 22}" class="base"/>')
    windows_info = summary["attribution"]
    n_all = windows_info["all"]["quarters"]
    start = day(windows_info["all"]["start"])
    end = day(summary["as_of"])
    title = f"The CTF's return less its passive benchmark, by source, in points, to {end}"
    every_label = f"{NUMBERS.get(n_all, n_all)} quarters from {start}"
    legend = [("box", BLUE, "Last four quarters"), ("box", ORANGE, every_label[0].upper() + every_label[1:])]
    return page(title, legend, "\n".join(parts), height)


def private_equity_figure(weights: pd.DataFrame, targets: pd.DataFrame) -> str:
    """Private equity's share of the fund, with the policy target and the
    range of five points either side, out to the last year the policy sets."""
    pe = targets[targets["asset_class"] == "Private Equity"].sort_values("effective")
    first = pd.Timestamp(year=weights.index.min().year, month=1, day=1)
    last = pd.Timestamp(year=max(pe["effective"].max().year, weights.index.max().year) + 1, month=1, day=1)
    height, left, right, top, bottom = 300, 48, 92, 10, 32
    shown = [*weights["weight"], *(pe["target"] - 0.05), *(pe["target"] + 0.05)]
    lo, hi = math.floor((min(shown) - 0.01) * 20) / 20, math.ceil((max(shown) + 0.01) * 20) / 20
    plot_w, plot_h = 760 - left - right, height - top - bottom
    span = (last - first).days

    def x(d):
        return left + plot_w * (pd.Timestamp(d) - first).days / span

    def y(v):
        return top + plot_h * (1 - (v - lo) / (hi - lo))

    parts = []
    for t in ticks(lo, hi, 4):
        parts.append(f'<line x1="{left}" x2="{left + plot_w}" y1="{y(t):.1f}" y2="{y(t):.1f}" class="grid"/>')
        parts.append(f'<text x="{left - 8}" y="{y(t) + 4:.1f}" class="axis" text-anchor="end">{t * 100:.0f}%</text>')
    for year in range(first.year, last.year):
        mid = pd.Timestamp(year=year, month=7, day=1)
        parts.append(f'<text x="{x(mid):.1f}" y="{height - 8}" class="axis" text-anchor="middle">{year}</text>')
        if year > first.year:
            jan = pd.Timestamp(year=year, month=1, day=1)
            parts.append(f'<line x1="{x(jan):.1f}" x2="{x(jan):.1f}" y1="{height - bottom}" y2="{height - bottom + 5}" class="base"/>')
    steps = list(zip(pe["effective"], [*pe["effective"].iloc[1:], last], pe["target"]))
    upper = [f"{x(a):.1f},{y(t + 0.05):.1f} {x(b):.1f},{y(t + 0.05):.1f}" for a, b, t in steps]
    lower = [f"{x(b):.1f},{y(t - 0.05):.1f} {x(a):.1f},{y(t - 0.05):.1f}" for a, b, t in reversed(steps)]
    parts.append(f'<polygon points="{" ".join(upper + lower)}" fill="{BAND}"/>')
    target_line = []
    for start, end, target in steps:
        target_line += [f"{x(start):.1f},{y(target):.1f}", f"{x(end):.1f},{y(target):.1f}"]
    parts.append(f'<polyline points="{" ".join(target_line)}" fill="none" stroke="{GRAY}" stroke-width="1.5" stroke-dasharray="4 3"/>')
    final = steps[-1][2]
    parts.append(f'<text x="{x(last) + 8:.1f}" y="{y(final) + 4:.1f}" class="axis">Target {final * 100:g}%</text>')
    points = " ".join(f"{x(d):.1f},{y(w):.1f}" for d, w in weights["weight"].items())
    parts.append(f'<polyline points="{points}" fill="none" stroke="{BLUE}" stroke-width="2" stroke-linejoin="round"/>')
    for d, w in weights["weight"].items():
        parts.append(f'<circle cx="{x(d):.1f}" cy="{y(w):.1f}" r="4" fill="{BLUE}" stroke="#ffffff" stroke-width="2"/>')
    d, w = weights.index[-1], float(weights["weight"].iloc[-1])
    parts.append(f'<text x="{x(d):.1f}" y="{y(w) - 12:.1f}" class="value" text-anchor="middle">{w * 100:.1f}%</text>')
    title = "Private equity's share of the CTF, against the policy target and range"
    legend = [("line", BLUE, "Private equity's share"), ("dash", GRAY, "Policy target"), ("box", BAND, "Five points either side")]
    return page(title, legend, "\n".join(parts), height)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=pathlib.Path, default=ROOT / "output", help="the output folder of a run")
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "docs")
    args = parser.parse_args(argv)
    summary = json.loads((args.run / "summary.json").read_text(encoding="utf-8"))
    daily = pd.read_csv(args.run / "estimate_daily.csv", index_col="date", parse_dates=True)["estimate"]
    months = pd.read_csv(args.run / "estimate_months.csv", index_col="month", parse_dates=["month", "base"])
    windows = pd.read_csv(args.run / "attribution_windows.csv", index_col=0)
    weights = pd.read_csv(args.run / "private_equity_weight.csv", index_col="date", parse_dates=True)
    targets = pd.read_csv(args.run / "policy_targets.csv", parse_dates=["effective"])
    figures = {
        "estimate": estimate_figure(summary, daily, months),
        "attribution": attribution_figure(summary, windows),
        "private-equity": private_equity_figure(weights, targets),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    for name, text in figures.items():
        target = args.out / f"{name}.svg"
        target.write_text(text, encoding="utf-8")
        print(target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
