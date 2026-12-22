"""WSIB's public equity managers, from pages 6 and 7 of each quarterly report.

Each manager is measured against the benchmark WSIB sets for its market:
the MSCI ACWI IMI for the global managers, the developed and emerging
market benchmarks for the non-US managers, and the MSCI US IMI for the US
mandate. Returns are WSIB's, after fees.

    excess        r - b, the manager's return less its benchmark's
    hit rate      share of quarters with r > b
    tracking      standard deviation of quarterly excess returns, times 2
    error         (a year has four quarters, and the square root of 4 is 2)
    information   average quarterly excess return times 4, over tracking error
    ratio
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pandas as pd

from . import risk
from .returns import annualize_periods

HORIZONS = ("qtr", "1y", "3y", "5y", "10y")
MIN_QUARTERS = 8


@dataclasses.dataclass
class Managers:
    as_of: pd.Timestamp
    latest: pd.DataFrame
    history: pd.DataFrame
    excess: pd.DataFrame
    composites: pd.DataFrame


def _benchmark_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """The benchmark line of each composite, by quarter, market and group."""
    return frame[frame["kind"] == "benchmark"].set_index(["quarter", "section", "group"])


def quarterly_excess(managers: pd.DataFrame) -> pd.DataFrame:
    """One row per manager and composite and quarter: its return, its
    benchmark's and the difference. A manager is measured against the
    benchmark of the composite it sits under."""
    frame = managers.copy()
    frame["quarter"] = pd.to_datetime(frame["quarter"])
    bench = _benchmark_rows(frame)
    rows = frame[frame["kind"].isin(["manager", "composite"])].copy()
    keys = list(zip(rows["quarter"], rows["section"], rows["group"]))
    rows["benchmark_qtr"] = [bench["qtr"].get(k, np.nan) for k in keys]
    rows["excess"] = rows["qtr"] - rows["benchmark_qtr"]
    return rows[["quarter", "section", "group", "kind", "label", "benchmark", "qtr", "benchmark_qtr", "excess"]]


def history(excess: pd.DataFrame) -> pd.DataFrame:
    """Each manager's record across the reports: quarters, hit rate, the
    linked excess return a year, tracking error and information ratio
    (the last two only with at least eight quarters)."""
    rows = []
    for (section, label), part in excess[excess["kind"] == "manager"].groupby(["section", "label"]):
        # A manager keeps its group in every report; the label alone repeats
        # across markets (GQG and LSV run global and emerging mandates).
        part = part.dropna(subset=["qtr", "benchmark_qtr"]).sort_values("quarter")
        n = len(part)
        if n == 0:
            continue
        growth = float(np.prod(1 + part["qtr"]))
        bench = float(np.prod(1 + part["benchmark_qtr"]))
        r, b = part.set_index("quarter")["qtr"], part.set_index("quarter")["benchmark_qtr"]
        enough = n >= MIN_QUARTERS
        rows.append({
            "section": section, "manager": label, "benchmark": part["benchmark"].iloc[-1], "quarters": n,
            "first": part["quarter"].iloc[0], "last": part["quarter"].iloc[-1],
            "hit_rate": float((part["excess"] > 0).mean()),
            "return_a_year": annualize_periods(growth - 1, n, 4) if n >= 4 else growth - 1,
            "benchmark_a_year": annualize_periods(bench - 1, n, 4) if n >= 4 else bench - 1,
            "tracking_error": risk.tracking_error(r, b, per_year=4) if enough else math.nan,
            "information_ratio": risk.information_ratio(r, b, per_year=4) if enough else math.nan,
        })
    out = pd.DataFrame(rows)
    out["excess_a_year"] = out["return_a_year"] - out["benchmark_a_year"]
    return out.sort_values(["section", "manager"]).reset_index(drop=True)


def latest(managers: pd.DataFrame, values: pd.DataFrame) -> pd.DataFrame:
    """The latest report: each manager's market value, its share of public
    equity, and its returns and excess returns over each horizon."""
    frame = managers.copy()
    frame["quarter"] = pd.to_datetime(frame["quarter"])
    as_of = frame["quarter"].max()
    now = frame[frame["quarter"] == as_of]
    bench = _benchmark_rows(now)
    vals = values.copy()
    vals["quarter"] = pd.to_datetime(vals["quarter"])
    vals = vals[vals["quarter"] == as_of].groupby(["section", "label"])["market_value"].sum()
    total = vals.sum()
    rows = []
    for _, row in now[now["kind"] == "manager"].iterrows():
        key = (as_of, row["section"], row["group"])
        b = bench.loc[key] if key in bench.index else None
        out = {"section": row["section"], "group": row["group"], "manager": row["label"], "benchmark": row["benchmark"],
               "market_value": vals.get((row["section"], row["label"]), np.nan)}
        out["share"] = out["market_value"] / total
        for h in HORIZONS:
            out[h] = row[h]
            out[f"excess_{h}"] = row[h] - b[h] if b is not None else np.nan
        rows.append(out)
    return pd.DataFrame(rows)


def composites(excess: pd.DataFrame) -> pd.DataFrame:
    """Each market's composite against its benchmark, linked over the
    quarters in the reports."""
    rows = []
    for (section, label), part in excess[excess["kind"] == "composite"].groupby(["section", "label"], sort=False):
        part = part.dropna(subset=["qtr", "benchmark_qtr"]).sort_values("quarter")
        n = len(part)
        r, b = float(np.prod(1 + part["qtr"]) - 1), float(np.prod(1 + part["benchmark_qtr"]) - 1)
        rows.append({"section": section, "composite": label, "quarters": n,
                     "return_a_year": annualize_periods(r, n, 4) if n > 4 else r,
                     "benchmark_a_year": annualize_periods(b, n, 4) if n > 4 else b,
                     "hit_rate": float((part["excess"] > 0).mean())})
    out = pd.DataFrame(rows)
    out["excess_a_year"] = out["return_a_year"] - out["benchmark_a_year"]
    return out


def analyze(managers: pd.DataFrame, values: pd.DataFrame) -> Managers:
    excess = quarterly_excess(managers)
    return Managers(as_of=pd.to_datetime(managers["quarter"]).max(), latest=latest(managers, values),
                    history=history(excess), excess=excess, composites=composites(excess))
