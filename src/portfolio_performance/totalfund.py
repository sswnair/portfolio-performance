"""A euro pension fund that invests through US mutual funds, measured
against its policy benchmark quarter by quarter.

The fund
    Three sleeves, each run by a real mutual fund and measured against an
    index, with a policy weight and a currency hedge:

        US equity              Growth Fund of America (AGTHX)   S&P 500 total return       40%  unhedged
        International equity   EUPAC Fund (AEPGX)               MSCI ACWI ex USA (ACWX)    25%  unhedged
        US bonds               PIMCO Total Return (PTTRX)       US aggregate bonds (AGG)   35%  hedged to euros

    The fund starts at policy weights. Weights drift with returns, and at
    each quarter end the fund goes back to policy only if a sleeve is more
    than five points away. Contributions of 40 come in at the end of every
    first quarter and benefits of 15 go out at the end of every quarter,
    split across the sleeves in proportion to their size, so they never
    change the weights. The policy benchmark goes back to policy weights
    every quarter.

Returns
    A sleeve's dollar return for a quarter compounds its three monthly
    returns. Its euro return adds the change in the euro value of a dollar
    and, for the hedged sleeve, a three-month forward struck at the start of
    the quarter (attribution.hedged_return). The forward's rates are the ECB
    deposit facility rate and the 3-month Treasury bill rate in force at the
    start of the quarter, times days / 360. Flows fall at quarter ends, so
    the quarterly return is a true time-weighted return.

The fund's size, flows, policy weights and rebalancing rule are made up.
Every return, exchange rate and interest rate is real.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

from . import attribution as at
from .returns import irr

SLEEVES = pd.DataFrame(
    [
        {"sleeve": "US equity", "manager": "AGTHX", "benchmark": "^SP500TR", "policy": 0.40, "hedge": 0.0},
        {"sleeve": "International equity", "manager": "AEPGX", "benchmark": "ACWX", "policy": 0.25, "hedge": 0.0},
        {"sleeve": "US bonds", "manager": "PTTRX", "benchmark": "AGG", "policy": 0.35, "hedge": 1.0},
    ]
).set_index("sleeve")
EFFECTS = ["allocation", "selection", "interaction", "currency", "cross"]


@dataclasses.dataclass(frozen=True)
class Settings:
    start_value: float = 1_000.0
    contribution: float = 40.0
    benefits: float = 15.0
    band: float = 0.05


@dataclasses.dataclass
class TotalFund:
    """Quarter by quarter results: amounts in millions of euros, rates as decimals."""

    quarters: pd.DatetimeIndex
    weights: pd.DataFrame            # actual weights at the start of each quarter
    local: pd.DataFrame              # each manager's and index's dollar return
    sleeve_returns: pd.DataFrame     # each sleeve's euro return
    benchmark_returns: pd.DataFrame  # each index's euro return, hedged as policy
    fund: pd.Series                  # the fund's time-weighted euro return, after the funds' fees
    fund_gross: pd.Series            # the same before the funds' fees
    benchmark: pd.Series             # the policy benchmark's euro return
    fund_local: pd.Series            # the fund's return in dollars, before currency
    cash_eur: pd.Series              # the euro cash return for the quarter
    dollar: pd.Series                # the change in the euro value of a dollar over the quarter
    values: pd.Series                # fund value at each quarter end, after flows
    flows: pd.Series                 # net external flow at each quarter end
    rebalanced: list                 # quarter ends when the fund went back to policy
    effects: pd.DataFrame            # Karnosky-Singer effects by quarter
    by_sleeve: pd.DataFrame          # effects by quarter and sleeve
    currency: pd.DataFrame           # unhedged and hedged currency results by quarter
    settings: Settings


def quarterly_inputs(monthly: pd.DataFrame, fx_month_end: pd.Series, tbill: pd.Series, deposit: pd.Series) -> pd.DataFrame:
    """Quarterly dollar returns for every ticker, the quarter's change in the
    euro value of a dollar, and both cash rates in force at the start of the
    quarter (percent a year). Only complete quarters are kept."""
    complete = monthly.groupby(monthly.index.to_period("Q")).filter(lambda g: len(g) == 3)
    returns = (1 + complete).groupby(complete.index.to_period("Q")).prod() - 1
    returns.index = returns.index.to_timestamp(how="end").normalize()
    fx = fx_month_end.resample("QE").last()
    euro_per_dollar_change = (fx.shift(1) / fx - 1).rename("fx_change")
    start_tbill = tbill.resample("QE").last().shift(1).rename("usd_rate")
    start_deposit = deposit.resample("QE").last().shift(1).rename("eur_rate")
    out = pd.concat([returns, euro_per_dollar_change, start_tbill, start_deposit], axis=1, join="inner")
    return out.dropna(subset=["fx_change", "usd_rate", "eur_rate"])


def build(inputs: pd.DataFrame, settings: Settings = Settings(), expense_ratios: dict[str, float] | None = None) -> TotalFund:
    """Runs the fund quarter by quarter from `quarterly_inputs`. With
    expense_ratios (ticker: annual rate), it also works out the return
    before each fund's expenses, adding back rate * days / 365 a quarter."""
    tickers = list(SLEEVES["manager"]) + list(SLEEVES["benchmark"])
    frame = inputs.dropna(subset=tickers)
    if frame.empty:
        raise ValueError("no quarter has returns for every fund and index, an exchange rate and both cash rates")
    quarters = pd.DatetimeIndex(frame.index)
    policy, hedge = SLEEVES["policy"], SLEEVES["hedge"]
    values = policy * settings.start_value
    rows = {k: [] for k in ("w", "rp", "rb", "eff", "seg", "cur", "fund", "gross", "bench", "loc", "cash", "total", "flow", "e")}
    fees = pd.Series([(expense_ratios or {}).get(m, 0.0) for m in SLEEVES["manager"]], index=SLEEVES.index)
    rebalanced = []
    for k, quarter in enumerate(quarters):
        start = quarter - pd.offsets.QuarterEnd(1)
        days = (quarter - start).days / 360.0
        e = frame.at[quarter, "fx_change"]
        cl, cb = frame.at[quarter, "usd_rate"] / 100 * days, frame.at[quarter, "eur_rate"] / 100 * days
        weights = values / values.sum()
        rp_local = pd.Series(frame.loc[quarter, list(SLEEVES["manager"])].to_numpy(dtype=float), index=SLEEVES.index)
        rb_local = pd.Series(frame.loc[quarter, list(SLEEVES["benchmark"])].to_numpy(dtype=float), index=SLEEVES.index)
        rp = at.hedged_return(rp_local, e, cl, cb, hedge)
        rb = at.hedged_return(rb_local, e, cl, cb, hedge)
        seg, cross = at.karnosky_singer(weights, policy, rp_local, rb_local, hedge, hedge, e, cl, cb)
        rows["w"].append(weights)
        rows["rp"].append(rp)
        rows["rb"].append(rb)
        rows["seg"].append(seg.assign(quarter=quarter))
        rows["eff"].append({**seg.sum().to_dict(), "cross": cross})
        rows["cur"].append(at.currency_split(weights, rp_local, hedge, e, cl, cb))
        rows["fund"].append(float((weights * rp).sum()))
        gross_local = rp_local + fees * (quarter - start).days / 365.0
        rows["gross"].append(float((weights * at.hedged_return(gross_local, e, cl, cb, hedge)).sum()))
        rows["bench"].append(float((policy * rb).sum()))
        rows["loc"].append(float((weights * rp_local).sum()))
        rows["cash"].append(cb)
        rows["e"].append(e)
        values = values * (1 + rp)
        flow = (settings.contribution if quarter.month == 3 else 0.0) - settings.benefits
        values = values + flow * values / values.sum()
        if (values / values.sum() - policy).abs().max() > settings.band:
            values = policy * values.sum()
            rebalanced.append(quarter)
        rows["total"].append(float(values.sum()))
        rows["flow"].append(flow)

    local_cols = frame[tickers].copy()
    return TotalFund(
        quarters=quarters,
        weights=pd.DataFrame(rows["w"], index=quarters),
        local=local_cols,
        sleeve_returns=pd.DataFrame(rows["rp"], index=quarters),
        benchmark_returns=pd.DataFrame(rows["rb"], index=quarters),
        fund=pd.Series(rows["fund"], index=quarters, name="fund"),
        fund_gross=pd.Series(rows["gross"], index=quarters, name="fund_gross"),
        benchmark=pd.Series(rows["bench"], index=quarters, name="benchmark"),
        fund_local=pd.Series(rows["loc"], index=quarters, name="fund_local"),
        cash_eur=pd.Series(rows["cash"], index=quarters, name="cash"),
        dollar=pd.Series(rows["e"], index=quarters, name="dollar"),
        values=pd.Series(rows["total"], index=quarters, name="value"),
        flows=pd.Series(rows["flow"], index=quarters, name="flow"),
        rebalanced=rebalanced,
        effects=pd.DataFrame(rows["eff"], index=quarters)[EFFECTS],
        by_sleeve=pd.concat(rows["seg"]),
        currency=pd.DataFrame(rows["cur"], index=quarters),
        settings=settings,
    )


def window(tf: TotalFund, years: float | None = None, end=None, since=None) -> pd.DatetimeIndex:
    """The quarters in a trailing window ending at `end` (default: the last
    quarter): the last `years` years, or everything from `since`."""
    end = pd.Timestamp(end) if end is not None else tf.quarters[-1]
    q = tf.quarters[tf.quarters <= end]
    if since is not None:
        return q[q > pd.Timestamp(since)]
    if years is None:
        return q
    n = int(round(years * 4))
    return q[-n:] if len(q) >= n else pd.DatetimeIndex([])


def linked_effects(tf: TotalFund, quarters: pd.DatetimeIndex | None = None) -> pd.Series:
    """Karnosky-Singer effects linked over some quarters (default: all), adding
    up to the fund's cumulative return less the benchmark's."""
    q = tf.quarters if quarters is None else quarters
    return at.carino_link(tf.effects.loc[q], tf.fund.loc[q], tf.benchmark.loc[q])


def linked_by_sleeve(tf: TotalFund, quarters: pd.DatetimeIndex | None = None) -> pd.DataFrame:
    q = tf.quarters if quarters is None else quarters
    out = {}
    for sleeve, part in tf.by_sleeve.groupby(level=0):
        part = part.set_index("quarter").loc[q, ["allocation", "selection", "interaction", "currency"]]
        out[sleeve] = at.carino_link(part, tf.fund.loc[q], tf.benchmark.loc[q])
    return pd.DataFrame(out).T


def linked_currency(tf: TotalFund, quarters: pd.DatetimeIndex | None = None) -> pd.Series:
    """The dollar's moves on unhedged sleeves and the result of the hedges,
    linked so they add up to the fund's cumulative euro return less its
    cumulative dollar return."""
    q = tf.quarters if quarters is None else quarters
    return at.carino_link(tf.currency.loc[q], tf.fund.loc[q], tf.fund_local.loc[q])


def per_year(linked: pd.Series, fund: pd.Series, benchmark: pd.Series, years: float) -> pd.Series:
    """Linked effects over a window longer than a year, scaled in proportion
    so they add up to the annualized return less the annualized benchmark
    return, the excess return a year that the performance table shows."""
    cumulative = float(np.prod(1 + fund) - np.prod(1 + benchmark))
    annual = float(np.prod(1 + fund) ** (1 / years) - np.prod(1 + benchmark) ** (1 / years))
    if abs(cumulative) < 1e-12:
        return linked * 0.0
    return linked * (annual / cumulative)


def by_year(tf: TotalFund) -> pd.DataFrame:
    """Calendar-year returns, with each year's quarterly effects linked so
    they add up to the year's excess return."""
    rows = []
    for year, quarters in tf.fund.groupby(tf.quarters.year).groups.items():
        q = pd.DatetimeIndex(quarters)
        fund, bench = float(np.prod(1 + tf.fund.loc[q]) - 1), float(np.prod(1 + tf.benchmark.loc[q]) - 1)
        rows.append({"year": year, "quarters": len(q), "fund": fund, "benchmark": bench, "excess": fund - bench,
                     **linked_effects(tf, q).to_dict()})
    return pd.DataFrame(rows).set_index("year")


def money_weighted(tf: TotalFund) -> float:
    """The plan's IRR: the starting value and contributions paid in, benefits
    taken out and the final value received, all at quarter ends."""
    start = tf.quarters[0] - pd.offsets.QuarterEnd(1)
    dates = [start, *tf.quarters]
    flows = [-tf.settings.start_value, *(-tf.flows).tolist()]
    flows[-1] += float(tf.values.iloc[-1])
    return irr(dates, flows)
