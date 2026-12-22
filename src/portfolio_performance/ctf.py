"""The Commingled Trust Fund quarter by quarter, from WSIB's quarterly reports.

Every return here is WSIB's own: time-weighted, after fees, quarter by
quarter. Private markets carry the latest valuation known plus the cash
flows since, so their returns run about a quarter behind public markets.

Where the excess return over the passive benchmark came from, each quarter:

    fund - passive = (IVA - passive)                       policy mix
                   + sum (w_i - t_i)(b_i - B)                asset allocation
                   + sum t_i (r_i - b_i)                     selection
                   + sum (w_i - t_i)(r_i - b_i)              interaction
                   + overlay                                 cash overlay
                   + fund - sum w_i r_i - overlay
                     - (IVA - B)                             other

    w_i  weight of asset class i at the start of the quarter (the last report)
    t_i  its policy target at the start of the quarter
    r_i  its return, b_i its benchmark's return
    B    sum t_i b_i, the policy benchmark rebuilt from its parts

The passive benchmark is 69% MSCI ACWI IMI and 31% Bloomberg Universal; the
IVA benchmark weights each class's own benchmark by its target, so IVA minus
passive is what the choice of a mix with private markets added. The overlay
line is WSIB's own: the gain or loss of the futures that invest the cash,
as a share of the fund. "Other" is what the quarterly figures cannot
explain: flows within the quarter, compounding, and the gap between B and
the IVA benchmark WSIB calculates month by month.

Quarters are linked with Carino's method, so the effects of a longer window
add up to its excess return.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

from .attribution import brinson_fachler, carino_link
from .returns import annualize_periods

ASSET_CLASSES = ("Fixed Income", "Tangible Assets", "Real Estate", "Public Equity", "Private Equity", "Innovation", "Cash")
PRIVATE = ("Tangible Assets", "Real Estate", "Private Equity", "Innovation")
TOTAL_LINES = ("fund", "passive", "iva", "tucs_public", "tucs_all")
EFFECTS = ("policy", "allocation", "selection", "overlay", "other")


@dataclasses.dataclass
class CTF:
    quarters: pd.DatetimeIndex
    values: pd.Series
    market_values: pd.DataFrame
    weights: pd.DataFrame
    weights_overlay: pd.DataFrame
    returns: pd.DataFrame
    benchmarks: pd.DataFrame
    total: pd.DataFrame
    trailing: pd.DataFrame
    targets: pd.DataFrame
    unfunded: pd.DataFrame


def targets_at(schedule: pd.DataFrame, date) -> pd.Series:
    """The target of each asset class in force on `date`. Private credit has
    a target from 2026 but no money and no benchmark in the reports yet;
    the policy says fixed income makes up for it until it is invested, so
    its target is counted with fixed income's."""
    date = pd.Timestamp(date)
    live = schedule[schedule["effective"] <= date]
    if live.empty:
        raise ValueError(f"no policy targets in force on {date:%Y-%m-%d}")
    latest = live[live["effective"] == live["effective"].max()].set_index("asset_class")["target"]
    out = latest.reindex(ASSET_CLASSES).fillna(0.0)
    out["Fixed Income"] += float(latest.get("Private Credit", 0.0))
    return out


def build(allocation: pd.DataFrame, performance: pd.DataFrame, unfunded: pd.DataFrame, schedule: pd.DataFrame) -> CTF:
    """The quarterly tables as one CTF, a column per asset class."""
    alloc = allocation.copy()
    alloc["quarter"] = pd.to_datetime(alloc["quarter"])
    perf = performance.copy()
    perf["quarter"] = pd.to_datetime(perf["quarter"])
    quarters = pd.DatetimeIndex(sorted(alloc["quarter"].unique()))
    gaps = [b for a, b in zip(quarters, quarters[1:]) if b != a + pd.offsets.QuarterEnd(1)]
    if gaps:
        raise ValueError(f"quarterly reports are missing before {', '.join(f'{g:%b %Y}' for g in gaps)}")
    mv = alloc.pivot(index="quarter", columns="asset_class", values="market_value").reindex(columns=list(ASSET_CLASSES)).fillna(0.0)
    values = perf[(perf["asset_class"] == "Total Fund") & (perf["role"] == "fund")].set_index("quarter")["market_value"]
    funds = perf[perf["role"] == "fund"].pivot(index="quarter", columns="asset_class", values="qtr")
    bench = perf[perf["role"] == "benchmark"].pivot(index="quarter", columns="asset_class", values="qtr")
    total = perf[perf["asset_class"] == "Total Fund"].pivot(index="quarter", columns="role", values="qtr").rename(columns={"fund": "fund"})
    latest = perf[perf["quarter"] == quarters[-1]].set_index(["asset_class", "role"])
    unf = unfunded.copy()
    unf["quarter"] = pd.to_datetime(unf["quarter"])
    unf = unf.dropna(subset=["unfunded"]).pivot(index="quarter", columns="asset_class", values="unfunded")
    targets = pd.DataFrame({q: targets_at(schedule, q - pd.offsets.QuarterEnd(1) + pd.Timedelta(days=1)) for q in quarters}).T
    return CTF(
        quarters=quarters, values=values.loc[quarters], market_values=mv.loc[quarters],
        weights=mv.div(values, axis=0).loc[quarters],
        weights_overlay=alloc.pivot(index="quarter", columns="asset_class", values="weight_with_overlay").reindex(columns=list(ASSET_CLASSES)).fillna(0.0).loc[quarters],
        returns=funds.reindex(columns=list(ASSET_CLASSES) + ["Overlay", "Total Fund"]).loc[quarters],
        benchmarks=bench.reindex(columns=list(ASSET_CLASSES)).loc[quarters],
        total=total.reindex(columns=list(TOTAL_LINES)).loc[quarters],
        trailing=latest.reindex(columns=["label", "market_value", "weight", "qtr", "1y", "3y", "5y", "10y", "20y"]),
        targets=targets, unfunded=unf.reindex(quarters),
    )


def one_year_check(ctf: CTF, performance: pd.DataFrame) -> pd.DataFrame:
    """The four latest quarters linked, against the one-year return of the
    same report, for the fund and its two benchmarks."""
    perf = performance.copy()
    perf["quarter"] = pd.to_datetime(perf["quarter"])
    reported = perf[perf["asset_class"] == "Total Fund"].pivot(index="quarter", columns="role", values="1y")
    rows = {}
    for i in range(3, len(ctf.quarters)):
        q = ctf.quarters[i]
        window = ctf.total.iloc[i - 3:i + 1]
        rows[q] = {line: float(np.prod(1 + window[line]) - 1) - float(reported.loc[q, line]) for line in ("fund", "passive", "iva")}
    return pd.DataFrame(rows).T


def effects(ctf: CTF) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Each quarter's excess return over the passive benchmark split into
    the effects in the module notes (they add up exactly), and the
    allocation and selection effects of each asset class. The first
    quarter in the reports has no start weights, so it is left out."""
    rows, by_class = {}, []
    for before, q in zip(ctf.quarters, ctf.quarters[1:]):
        w = ctf.weights.loc[before, list(ASSET_CLASSES)]
        t = ctf.targets.loc[q, list(ASSET_CLASSES)]
        r = ctf.returns.loc[q, list(ASSET_CLASSES)].fillna(0.0)
        b = ctf.benchmarks.loc[q, list(ASSET_CLASSES)]
        missing = b.isna() & ((w != 0) | (t != 0))
        if missing.any():
            raise ValueError(f"{q:%b %Y}: no benchmark return for {', '.join(b.index[missing])}")
        b = b.fillna(0.0)
        bf = brinson_fachler(w, t, r, b)
        fund, passive, iva = (float(ctf.total.loc[q, k]) for k in ("fund", "passive", "iva"))
        overlay = float(ctf.returns.loc[q, "Overlay"]) if not pd.isna(ctf.returns.loc[q, "Overlay"]) else 0.0
        rebuilt = float((t * b).sum())
        explained = float((w * r).sum())
        rows[q] = {
            "fund": fund, "passive": passive, "iva": iva, "policy": iva - passive,
            "allocation": float(bf["allocation"].sum()), "selection": float(bf["selection"].sum() + bf["interaction"].sum()),
            "overlay": overlay, "other": fund - explained - overlay - (iva - rebuilt),
            "timing": fund - explained - overlay, "benchmark_gap": iva - rebuilt,
        }
        by_class.append(bf.assign(quarter=q, weight=w, target=t, ret=r, benchmark=b).reset_index(names="asset_class"))
    out = pd.DataFrame(rows).T
    out.index.name = "quarter"
    return out, pd.concat(by_class, ignore_index=True)


def linked(per_quarter: pd.DataFrame, quarters) -> pd.Series:
    """The effects over a run of quarters, linked with Carino's method so
    they add up to the linked fund return less the linked passive return."""
    part = per_quarter.loc[quarters]
    out = carino_link(part[list(EFFECTS)], part["fund"], part["passive"])
    out["fund"] = float(np.prod(1 + part["fund"]) - 1)
    out["passive"] = float(np.prod(1 + part["passive"]) - 1)
    out["iva"] = float(np.prod(1 + part["iva"]) - 1)
    return out


def linked_by_class(by_class: pd.DataFrame, per_quarter: pd.DataFrame, quarters) -> pd.DataFrame:
    """Allocation and selection (with interaction) of each asset class over a
    run of quarters, linked with the same Carino factors as the totals."""
    from .attribution import carino_k

    part = per_quarter.loc[quarters]
    total_k = carino_k(float(np.prod(1 + part["fund"]) - 1), float(np.prod(1 + part["passive"]) - 1))
    factors = {q: carino_k(float(part.loc[q, "fund"]), float(part.loc[q, "passive"])) / total_k for q in quarters}
    rows = by_class[by_class["quarter"].isin(quarters)].copy()
    rows["factor"] = rows["quarter"].map(factors)
    rows["allocation"] *= rows["factor"]
    rows["selection"] = (rows["selection"] + rows["interaction"]) * rows["factor"]
    return rows.groupby("asset_class")[["allocation", "selection"]].sum().reindex(list(ASSET_CLASSES))


def window(quarters: pd.DatetimeIndex, years: float) -> pd.DatetimeIndex:
    """The last `years` years of quarters."""
    n = int(round(years * 4))
    return quarters[-n:] if len(quarters) >= n else pd.DatetimeIndex([])


def per_year(total: float, quarters: int) -> float:
    return annualize_periods(total, quarters, 4) if quarters > 4 else total


def peers(ctf: CTF) -> pd.DataFrame:
    """The fund against the median US public fund over $1 billion (TUCS,
    adjusted by WSIB for its own fees), quarter by quarter."""
    t = ctf.total
    return pd.DataFrame({"fund": t["fund"], "median": t["tucs_public"], "difference": t["fund"] - t["tucs_public"]})
