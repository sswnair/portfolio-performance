"""Runs the quarterly review from a dataset: the total fund, the managers,
the private equity program and the pacing plan."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pandas as pd

from . import managers as mgr
from . import pacing
from . import privatemarkets as pm
from . import risk
from . import totalfund as tfm
from .returns import annualize_periods

PE_TARGET = 0.15
SHOCK = 0.30
PACING_YEARS = 30


@dataclasses.dataclass
class Dataset:
    """Everything a review needs, already parsed.

    monthly   dollar total returns by month, one column per ticker
    fx        US dollars per euro at each month end (ECB)
    tbill     3-month Treasury bill rate, percent, monthly average (FRED)
    deposit   ECB deposit facility rate, percent, monthly average
    panel     every fund in every WSIB report (private.PANEL_COLUMNS)
    peers     Oregon's funds in its latest report: vintage, irr, tvpi
    expense_ratios  each mutual fund's annual expense ratio, for returns before fees
    reported  each WSIB report's total line, with the program's since-inception IRR
    """

    monthly: pd.DataFrame
    fx: pd.Series
    tbill: pd.Series
    deposit: pd.Series
    panel: pd.DataFrame
    peers: pd.DataFrame | None
    expense_ratios: dict | None = None
    reported: pd.DataFrame | None = None


@dataclasses.dataclass
class Review:
    as_of: pd.Timestamp
    fund: tfm.TotalFund
    performance: pd.DataFrame
    years: pd.DataFrame
    attribution: pd.DataFrame
    effects_year: pd.Series
    effects_by_sleeve: pd.DataFrame
    currency: pd.DataFrame
    currency_by_year: pd.DataFrame
    fund_risk: dict
    money_weighted: float
    time_weighted: float
    managers: list
    program: pm.Program
    pacing: dict


def trailing(r: pd.Series, quarters: int) -> float:
    """Compound return over the last `quarters` quarters, annualized when
    that is a year or more (GIPS)."""
    if len(r) < quarters:
        return math.nan
    total = float(np.prod(1 + r.iloc[-quarters:]) - 1)
    return annualize_periods(total, quarters, 4) if quarters > 4 else total


def performance_table(tf: tfm.TotalFund) -> pd.DataFrame:
    """Quarter, year to date, 1, 3 and 5 years and since inception, a year
    and longer annualized, in euros."""
    last = tf.quarters[-1]
    ytd_quarters = int(((tf.quarters.year == last.year) & (tf.quarters <= last)).sum())
    series = {"Total fund": tf.fund, "Total fund before fees": tf.fund_gross, "Policy benchmark": tf.benchmark}
    for sleeve, row in tfm.SLEEVES.iterrows():
        series[sleeve] = tf.sleeve_returns[sleeve]
        series[f"{sleeve} index"] = tf.benchmark_returns[sleeve]
    rows = {}
    for name, r in series.items():
        rows[name] = {
            "quarter": float(r.iloc[-1]),
            "ytd": float(np.prod(1 + r.iloc[-ytd_quarters:]) - 1),
            "1y": trailing(r, 4),
            "3y": trailing(r, 12),
            "5y": trailing(r, 20),
            "inception": trailing(r, len(r)),
        }
    out = pd.DataFrame(rows).T
    out.loc["Excess"] = out.loc["Total fund"] - out.loc["Policy benchmark"]
    order = ["Total fund", "Total fund before fees", "Policy benchmark", "Excess"] + [
        n for n in series if n not in ("Total fund", "Total fund before fees", "Policy benchmark")]
    return out.loc[order]


def windows(tf: tfm.TotalFund) -> dict[str, pd.DatetimeIndex]:
    """The quarters in each window of the performance table."""
    last = tf.quarters[-1]
    out = {
        "quarter": tfm.window(tf, 0.25),
        "ytd": tfm.window(tf, since=pd.Timestamp(year=last.year - 1, month=12, day=31)),
        "1y": tfm.window(tf, 1), "3y": tfm.window(tf, 3), "5y": tfm.window(tf, 5), "inception": tf.quarters,
    }
    return {name: q for name, q in out.items() if len(q)}


def attribution_windows(tf: tfm.TotalFund) -> pd.DataFrame:
    """The excess return over each window of the performance table, split
    into its effects. Within a year (the quarter, the year to date and the
    last four quarters) the effects are linked with Carino's method and add
    up to the window's excess return. Over longer windows they are linked
    the same way and then scaled in proportion, so they add up to the
    excess return a year."""
    cols = {}
    for name, q in windows(tf).items():
        linked = tfm.linked_effects(tf, q)
        if len(q) > 4:
            linked = tfm.per_year(linked, tf.fund.loc[q], tf.benchmark.loc[q], len(q) / 4)
        cols[name] = linked
    out = pd.DataFrame(cols)
    out.loc["total"] = out.sum()
    return out


def currency_windows(tf: tfm.TotalFund) -> pd.DataFrame:
    """How much the fund's euro return differed from its dollar return over
    each window: the dollar's moves on the unhedged sleeves and the result
    of the hedge, linked and scaled the same way as the attribution."""
    cols = {}
    for name, q in windows(tf).items():
        linked = tfm.linked_currency(tf, q)
        if len(q) > 4:
            linked = tfm.per_year(linked, tf.fund.loc[q], tf.fund_local.loc[q], len(q) / 4)
        cols[name] = linked
    out = pd.DataFrame(cols)
    out.loc["total"] = out.sum()
    return out


def fund_risk(tf: tfm.TotalFund) -> dict:
    """The total fund against its policy benchmark, from quarterly euro returns."""
    stats = risk.summary(tf.fund, tf.benchmark, tf.cash_eur, per_year=4)
    stats["quarters"] = stats.pop("months")
    return stats


def pacing_plan(panel: pd.DataFrame, assets: float, beta: float) -> dict:
    """Fits the cash flow model to the WSIB funds and solves the yearly
    commitment that settles private equity at its target. Then a 30% fall in
    public markets in the year the program first reaches the target, with
    private equity marked down by its summed beta times the fall; the same
    fall with two years without new commitments after it; and the fall with
    private equity marked down half as far as public markets."""
    observed = pacing.profile(panel)
    params = pacing.fit(observed)
    fund = pacing.Fund(assets=assets, target=PE_TARGET, public_return=0.06, years=PACING_YEARS)
    share = pacing.solve_share(fund, params)
    base = pacing.simulate(fund, share, params)
    reached = pacing.first_year_at(base, PE_TARGET) or fund.years // 2
    pe_fall = min(max(beta, 0.0), 1.0) * SHOCK
    shocked = pacing.simulate(fund, share, params, shock_year=reached, shock=SHOCK, pe_shock=pe_fall)
    paused = pacing.simulate(fund, share, params, shock_year=reached, shock=SHOCK, pe_shock=pe_fall, pause_years=2)
    # The beta comes from quarters without a crash, so also the case where
    # private equity is marked down half as far as public markets fall.
    half = pacing.simulate(fund, share, params, shock_year=reached, shock=SHOCK, pe_shock=0.5 * SHOCK)
    return {"observed": observed, "model": pacing.model_profile(params, int(observed.index.max())), "params": params,
            "share": share, "reached": reached, "pe_fall": pe_fall, "base": base, "shocked": shocked, "paused": paused, "half": half,
            "back_keep": pacing.first_year_at(shocked, PE_TARGET, after=reached, from_above=True),
            "back_pause": pacing.first_year_at(paused, PE_TARGET, after=reached, from_above=True), "fund": fund}


def run(data: Dataset) -> Review:
    inputs = tfm.quarterly_inputs(data.monthly, data.fx, data.tbill, data.deposit)
    tf = tfm.build(inputs, expense_ratios=data.expense_ratios)
    last_year = tfm.window(tf, 1)
    years = tfm.by_year(tf)
    currency_years = []
    for year, quarters in tf.fund.groupby(tf.quarters.year).groups.items():
        q = pd.DatetimeIndex(quarters)
        currency_years.append({"year": year, **tfm.linked_currency(tf, q).to_dict()})
    start = tf.quarters[0] - pd.offsets.QuarterEnd(1)
    twr = annualize_periods(float(np.prod(1 + tf.fund) - 1), len(tf.fund), 4)
    managers = mgr.evaluate(data.monthly, data.tbill, start=start + pd.Timedelta(days=1), end=tf.quarters[-1])
    program = pm.analyze(data.panel, data.peers, data.monthly["ACWI"], data.monthly["^SP500TR"], data.reported)
    plan = pacing_plan(program.panel, float(tf.values.iloc[-1]), program.beta["summed"])
    return Review(
        as_of=tf.quarters[-1], fund=tf, performance=performance_table(tf), years=years,
        attribution=attribution_windows(tf), effects_year=tfm.linked_effects(tf, last_year),
        effects_by_sleeve=tfm.linked_by_sleeve(tf, last_year), currency=currency_windows(tf),
        currency_by_year=pd.DataFrame(currency_years).set_index("year"), fund_risk=fund_risk(tf),
        money_weighted=tfm.money_weighted(tf), time_weighted=twr, managers=managers, program=program, pacing=plan,
    )
