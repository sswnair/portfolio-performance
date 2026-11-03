"""The private equity program: performance, comparison with public markets,
J-curves, composites and peer quartiles, from the stacked WSIB reports.

Everything is in US dollars, the program's currency, and every cash flow is
dated at the end of the quarter in which the reports show it.
"""

from __future__ import annotations

import dataclasses
import math
import re

import numpy as np
import pandas as pd

from . import private as pe
from .returns import composite_return, dispersion

HORIZONS = (1, 3, 5)
MIN_AGE_TO_RANK = 3.0


def _name_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def link_funds(panel: pd.DataFrame, commitment_tolerance: float = 0.01, paid_in_tolerance: float = 0.10) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Give each fund one name across the reports, so that a renamed fund
    is not read as one fund wound up and another started.

    Two rules. Names that differ only in punctuation, spacing or case are
    the same fund (a report now and then drops a full stop). Then, between
    two reports in a row, a fund that disappears and one that appears with
    the same initial investment date and strategy, a commitment within 1
    percent and paid-in capital within 10 percent of the commitment are one
    fund under a new name. Each fund keeps the name of its latest report.

    Returns the panel and the links made by the second rule."""
    panel = panel.copy()
    panel["key"] = panel["fund"].map(_name_key)
    quarters = sorted(panel["quarter"].unique())
    renamed = {}
    links = []
    for before, after in zip(quarters, quarters[1:]):
        a = panel[panel["quarter"] == before].set_index("key")
        b = panel[panel["quarter"] == after].set_index("key")
        gone, new = a.index.difference(b.index), list(b.index.difference(a.index))
        for key in gone:
            old = a.loc[key]
            if pd.isna(old["initial_date"]):
                continue
            best, best_gap = None, None
            for cand in new:
                row = b.loc[cand]
                if row["initial_date"] != old["initial_date"] or row["strategy"] != old["strategy"]:
                    continue
                if abs(row["committed"] - old["committed"]) > commitment_tolerance * old["committed"]:
                    continue
                gap = abs(row["paid_in"] - old["paid_in"])
                if gap > paid_in_tolerance * old["committed"]:
                    continue
                if best_gap is None or gap < best_gap:
                    best, best_gap = cand, gap
            if best is not None:
                new.remove(best)
                renamed[key] = best
                links.append({"quarter": after, "old_name": old["fund"], "new_name": b.loc[best, "fund"]})

    def final_key(key: str) -> str:
        while key in renamed:
            key = renamed[key]
        return key

    panel["key"] = panel["key"].map(final_key)
    latest_name = panel.sort_values("quarter").groupby("key")["fund"].last()
    panel["fund"] = panel["key"].map(latest_name)
    return panel.drop(columns="key"), pd.DataFrame(links, columns=["quarter", "old_name", "new_name"])


def clean_panel(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One row per fund and quarter under one name per fund, with the
    vintage year taken from the initial investment date. Also returns the
    renamed funds."""
    panel = panel.copy()
    panel["quarter"] = pd.to_datetime(panel["quarter"])
    panel["initial_date"] = pd.to_datetime(panel["initial_date"])
    panel, links = link_funds(panel)
    panel = panel.drop_duplicates(["quarter", "fund"], keep="last")
    panel["vintage"] = panel["initial_date"].dt.year
    return panel.sort_values(["quarter", "strategy", "fund"]).reset_index(drop=True), links


def index_levels(monthly: pd.Series) -> pd.Series:
    """Quarter-end levels of a total return index rebuilt from its monthly
    returns, starting at 1 the month before the first return."""
    monthly = monthly.dropna()
    start = monthly.index[0] - pd.offsets.MonthEnd(1)
    levels = pd.concat([pd.Series([1.0], index=[start]), (1 + monthly).cumprod()])
    return levels.resample("QE").last().dropna()


def _or_nan(measure, *args) -> float:
    """A measure, or NaN where it has no meaning: a part of the program with
    no money going in or out has no IRR."""
    try:
        return measure(*args)
    except ValueError:
        return math.nan


def window_measures(g: pd.DataFrame, index: pd.Series) -> dict:
    """IRR and the public market equivalents for one point-to-point window."""
    return {"irr": _or_nan(pe.flows_irr, g), "ks_pme": _or_nan(pe.ks_pme, g, index),
            "direct_alpha": _or_nan(pe.direct_alpha, g, index), "long_nickels": _or_nan(pe.long_nickels, g, index),
            "pme_plus": _or_nan(pe.pme_plus, g, index)}


def horizon_rows(flows: pd.DataFrame, end, index: pd.Series, horizons=HORIZONS) -> pd.DataFrame:
    """IRR and public market equivalents over trailing windows ending at
    `end`, plus the whole period the reports cover."""
    end = pd.Timestamp(end)
    first = flows["quarter"].min()
    rows = []
    spans = [(f"{h} year" + ("s" if h > 1 else ""), end - pd.offsets.QuarterEnd(4 * h)) for h in horizons]
    if first not in [start for _, start in spans]:
        spans.append(("Whole period", first))
    for label, start in spans:
        if start < first:
            continue
        g = pe.window_grouped(flows, start, end)
        rows.append({"window": label, "start": start, "end": end, **window_measures(g, index)})
    return pd.DataFrame(rows).set_index("window")


def by_strategy(flows: pd.DataFrame, latest: pd.DataFrame, end, index: pd.Series) -> pd.DataFrame:
    """Each strategy over the whole period the reports cover, and its
    since-inception multiples in the latest report."""
    first = flows["quarter"].min()
    rows = []
    for strategy, part in flows.groupby("strategy"):
        try:
            g = pe.window_grouped(part, first, end)
        except ValueError:
            continue
        now = latest[latest["strategy"] == strategy]
        paid, dist, nav = now["paid_in"].sum(), now["distributed"].sum(), now["nav"].sum()
        measures = window_measures(g, index)
        rows.append({
            "strategy": strategy, "funds": int(len(now)), "committed": now["committed"].sum(), "nav": nav,
            "irr": measures["irr"], "ks_pme": measures["ks_pme"], "direct_alpha": measures["direct_alpha"],
            **pe.multiples(paid, dist, nav),
        })
    # Largest first; strategies with the same NAV (the paid-out ones) stay in
    # name order, whatever the pandas version.
    return pd.DataFrame(rows).set_index("strategy").sort_index().sort_values("nav", ascending=False, kind="mergesort")


FIRST_VINTAGE_SHOWN = 2000


MIN_PEERS = 5


def peer_breaks(peers: pd.DataFrame | None, min_peers: int = MIN_PEERS) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """Quartile breakpoints of the peers' IRR and TVPI by vintage. Peers sold
    in the secondary market are left out, because their figures stop at the
    sale, and a vintage needs at least `min_peers` funds to be used."""
    if peers is None or peers.empty:
        return None, None
    usable = peers[~peers["sold"].astype(bool)] if "sold" in peers else peers
    breaks_irr = pe.quartile_breaks(usable["irr"], usable["vintage"])
    breaks_tvpi = pe.quartile_breaks(usable["tvpi"], usable["vintage"])
    return breaks_irr[breaks_irr["funds"] >= min_peers], breaks_tvpi[breaks_tvpi["funds"] >= min_peers]


def by_vintage(latest: pd.DataFrame, peers: pd.DataFrame | None, first_shown: int = FIRST_VINTAGE_SHOWN) -> pd.DataFrame:
    """Since-inception results by vintage year in the latest report, with
    each vintage's median fund IRR and how many funds sit in each peer
    quartile. Vintages younger than three years are not ranked, nor are
    vintages with fewer than five peers. Vintages before `first_shown`, long
    since paid out, share one row."""
    as_of = latest["quarter"].max()
    breaks_irr, breaks_tvpi = peer_breaks(peers)
    rows = []
    dated = latest.dropna(subset=["vintage"])
    early = dated[dated["vintage"] < first_shown]
    if len(early):
        paid, dist, nav = early["paid_in"].sum(), early["distributed"].sum(), early["nav"].sum()
        rows.append({"vintage": f"Before {first_shown}", "funds": int(len(early)), "committed": early["committed"].sum(), "paid_in": paid,
                     "nav": nav, "median_irr": early["irr"].median(), **pe.multiples(paid, dist, nav), "ranked": False})
    for vintage, part in dated[dated["vintage"] >= first_shown].groupby("vintage"):
        paid, dist, nav = part["paid_in"].sum(), part["distributed"].sum(), part["nav"].sum()
        age = (as_of - pd.Timestamp(year=int(vintage), month=7, day=1)).days / 365.25
        row = {"vintage": int(vintage), "funds": int(len(part)), "committed": part["committed"].sum(), "paid_in": paid,
               "nav": nav, "median_irr": part["irr"].median(), **pe.multiples(paid, dist, nav), "ranked": False}
        if breaks_irr is not None and vintage in breaks_irr.index and age >= MIN_AGE_TO_RANK:
            ranks = [pe.quartile_rank(v, breaks_irr.loc[vintage]) for v in part["irr"]]
            ranks = [q for q in ranks if q is not None]
            tv = part["tvpi"] if "tvpi" in part else (part["distributed"] + part["nav"]) / part["paid_in"]
            tranks = [pe.quartile_rank(v, breaks_tvpi.loc[vintage]) for v in tv] if vintage in breaks_tvpi.index else []
            tranks = [q for q in tranks if q is not None]
            row.update({"ranked": True, "peers": int(breaks_irr.loc[vintage, "funds"]),
                        **{f"q{k}": ranks.count(k) for k in (1, 2, 3, 4)},
                        "top_half_irr": (sum(1 for q in ranks if q <= 2) / len(ranks)) if ranks else math.nan,
                        "top_half_tvpi": (sum(1 for q in tranks if q <= 2) / len(tranks)) if tranks else math.nan,
                        "peer_median_irr": breaks_irr.loc[vintage, "median"]})
        rows.append(row)
    return pd.DataFrame(rows).set_index("vintage")


def fund_returns(flows: pd.DataFrame) -> pd.DataFrame:
    """Each fund's quarterly Modified Dietz return with flows in the middle
    of the quarter, and the capital it is weighted by (beginning NAV plus
    half the net flow)."""
    rows = []
    for fund, part in flows.sort_values("quarter").groupby("fund"):
        prev = None
        for _, row in part.iterrows():
            if prev is not None and row["quarter"] == prev["quarter"] + pd.offsets.QuarterEnd(1) and not row["wound_up"]:
                net = row["contribution"] - row["distribution"]
                base = prev["nav"] + 0.5 * net
                if prev["nav"] > 0 and base > 0:
                    rows.append({"fund": fund, "strategy": row["strategy"], "quarter": row["quarter"],
                                 "return": (row["nav"] - prev["nav"] - net) / base, "weight": base})
            prev = row
    return pd.DataFrame(rows)


MIN_COMPOSITE_NAV = 10e6


def composites(fund_r: pd.DataFrame, min_funds: int = 6, min_nav: float = MIN_COMPOSITE_NAV) -> pd.DataFrame:
    """Each strategy as a composite of its funds, quarter by quarter: the
    asset-weighted return and the asset-weighted dispersion around it.

    A fund joins the composite in a quarter when its capital that quarter
    is at least `min_nav` (GIPS lets a composite set a minimum size); funds
    winding down with a few hundred thousand dollars left would otherwise
    show returns of plus or minus 100% on almost nothing. GIPS does not
    require dispersion for fewer than six portfolios, so those quarters
    show none."""
    rows = []
    members = fund_r[fund_r["weight"] >= min_nav]
    for (strategy, quarter), part in members.groupby(["strategy", "quarter"]):
        rows.append({
            "strategy": strategy, "quarter": quarter, "funds": len(part),
            "return": composite_return(part["return"], part["weight"]),
            "dispersion": dispersion(part["return"], part["weight"]) if len(part) >= min_funds else math.nan,
            "high": part["return"].max(), "low": part["return"].min(),
        })
    return pd.DataFrame(rows)


def dimson_beta(program: pd.Series, index_returns: pd.Series, lags: int = 1) -> dict:
    """Beta of the program's quarterly returns on the index's, this quarter
    and the `lags` quarters before, and their sum. Private equity marks lag
    public prices, so the summed beta is the fairer measure.

    Source: Dimson, E. (1979), "Risk Measurement when Shares are Subject to
    Infrequent Trading", Journal of Financial Economics 7(2)."""
    frame = pd.concat({"p": program, **{f"m{k}": index_returns.shift(k) for k in range(lags + 1)}}, axis=1, sort=True).dropna()
    X = np.column_stack([np.ones(len(frame))] + [frame[f"m{k}"] for k in range(lags + 1)])
    coef, *_ = np.linalg.lstsq(X, frame["p"].to_numpy(), rcond=None)
    return {"quarters": len(frame), "beta_now": float(coef[1]), "beta_lagged": float(sum(coef[2:])), "summed": float(sum(coef[1:]))}


@dataclasses.dataclass
class Program:
    panel: pd.DataFrame
    flows: pd.DataFrame
    latest: pd.DataFrame
    as_of: pd.Timestamp
    horizons: pd.DataFrame
    horizons_sp500: pd.DataFrame
    strategies: pd.DataFrame
    vintages: pd.DataFrame
    j_curve: pd.DataFrame
    composites: pd.DataFrame
    returns: pd.Series
    index_returns: pd.Series
    beta: dict
    totals: dict
    renamed: pd.DataFrame
    reported: pd.DataFrame | None
    peers_as_of: pd.Timestamp | None


def analyze(panel: pd.DataFrame, peers: pd.DataFrame | None, acwi_monthly: pd.Series, sp500_monthly: pd.Series,
            reported: pd.DataFrame | None = None) -> Program:
    panel, renamed = clean_panel(panel)
    flows = pe.quarterly_flows(panel)
    as_of = panel["quarter"].max()
    latest = panel[panel["quarter"] == as_of].copy()
    latest["tvpi"] = (latest["distributed"] + latest["nav"]) / latest["paid_in"].where(latest["paid_in"] > 0)
    acwi, sp500 = index_levels(acwi_monthly), index_levels(sp500_monthly)
    grouped = pe.group_flows(flows)
    program = pe.program_returns(grouped)
    index_returns = acwi.pct_change().reindex(program.index)
    paid, dist, nav = latest["paid_in"].sum(), latest["distributed"].sum(), latest["nav"].sum()
    fund_r = fund_returns(flows)
    return Program(
        panel=panel, flows=flows, latest=latest, as_of=as_of,
        horizons=horizon_rows(flows, as_of, acwi), horizons_sp500=horizon_rows(flows, as_of, sp500),
        strategies=by_strategy(flows, latest, as_of, acwi), vintages=by_vintage(latest, peers),
        j_curve=pe.reported_j_curve(panel), composites=composites(fund_r), returns=program, index_returns=index_returns,
        beta=dimson_beta(program, acwi.pct_change()),
        totals={"funds": int(len(latest)), "committed": latest["committed"].sum(), "paid_in": paid, "distributed": dist,
                "nav": nav, "unfunded": latest["unfunded"].sum(), "reports": int(panel["quarter"].nunique()),
                "first": panel["quarter"].min(), **pe.multiples(paid, dist, nav)},
        renamed=renamed, reported=reported,
        peers_as_of=pd.Timestamp(peers["as_of"].iloc[0]) if peers is not None and "as_of" in peers and len(peers) else None,
    )
