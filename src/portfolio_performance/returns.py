"""Returns under the GIPS 2020 rules.

Signs: an external cash flow is positive when money comes into the
portfolio (a contribution or subscription) and negative when it leaves (a
withdrawal or redemption). Values are market values after the day's flows.

Time-weighted return (TWR)
    With a valuation on every day that has a flow, the return for each day is
        flows at the end of the day     r_t = (V_t - F_t) / V_t-1 - 1
        flows at the start of the day   r_t = V_t / (V_t-1 + F_t) - 1
    and the days are linked geometrically. A flow then has no effect on the
    return, which is the point: the manager does not control flows.

Modified Dietz
    When there is no valuation at each flow:
        R = (V1 - V0 - sum F_i) / (V0 + sum w_i F_i),  w_i = days left after F_i / days in the period
    GIPS 2020 accepts it for periods up to a month for composites, and for
    a quarter for private market investments valued quarterly.

Linking and annualizing
    linked return        prod(1 + r_t) - 1
    annualized return    (1 + R)^(1 / years) - 1, years = days / 365.25
    GIPS 2020 does not allow returns for periods under a year to be annualized.

Money-weighted return (IRR)
    The rate r that solves sum CF_i / (1 + r)^(days_i / 365) = 0, with the
    final value as the last flow. Here flows are signed from the investor's
    side: money paid in is negative and money received is positive.

Gross and net of fees
    net = gross - fees as a share of the period's starting value; for a fund,
    gross is the net return with the period's fees added back.

Composites
    The composite return is the average of its portfolios' returns weighted
    by beginning value plus weighted flows. Dispersion is the asset-weighted
    standard deviation of the portfolio returns around it,
        sqrt(sum w_i (r_i - R_c)^2),
    or the equal-weighted one with n - 1 in the denominator.

Source: CFA Institute, Global Investment Performance Standards (GIPS) for
Firms, 2020 edition, provisions 2.A and 2.B, and the GIPS 2020 guidance
statements on calculation methodology.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import brentq

DAYS_IN_YEAR = 365.25


def daily_twr(values: pd.Series, flows: pd.Series | None = None, start_value: float | None = None, timing: str = "end") -> pd.Series:
    """The return for each valuation day.

    values       market value after each day's flows, indexed by date
    flows        external flows on each day (missing days mean no flow)
    start_value  the value before the first day; without it, the first
                 day has no return and is dropped
    """
    if timing not in ("end", "start"):
        raise ValueError("timing must be 'end' or 'start'")
    values = values.astype(float)
    flows = (flows if flows is not None else pd.Series(0.0, index=values.index)).reindex(values.index).fillna(0.0).astype(float)
    previous = values.shift(1)
    if start_value is not None:
        previous.iloc[0] = start_value
    if timing == "end":
        out = (values - flows) / previous - 1
    else:
        out = values / (previous + flows) - 1
    out = out.dropna()
    if (previous.loc[out.index] <= 0).any():
        raise ValueError("a time-weighted return needs a positive value at the start of every day")
    return out


def link(returns: Iterable[float]) -> float:
    """prod(1 + r) - 1."""
    return float(np.prod([1.0 + r for r in returns]) - 1.0)


def annualize(total: float, start, end) -> float:
    """The annual rate for a return earned from start to end. Refuses periods
    under a year, as GIPS 2020 requires."""
    years = (pd.Timestamp(end) - pd.Timestamp(start)).days / DAYS_IN_YEAR
    if years < 1 - 1e-9:
        raise ValueError("GIPS does not allow a return for less than a year to be annualized")
    return (1.0 + total) ** (1.0 / years) - 1.0


def annualize_periods(total: float, periods: int, per_year: int) -> float:
    """The annual rate for a return earned over a number of equal periods."""
    if periods < per_year:
        raise ValueError("GIPS does not allow a return for less than a year to be annualized")
    return (1.0 + total) ** (per_year / periods) - 1.0


def modified_dietz(v0: float, v1: float, flows: Sequence[tuple[object, float]], start, end) -> float:
    """Modified Dietz return from start to end, flows as (date, amount)."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    days = (end - start).days
    if days <= 0:
        raise ValueError("the period must end after it starts")
    net = sum(amount for _, amount in flows)
    weighted = 0.0
    for date, amount in flows:
        date = pd.Timestamp(date)
        if not start <= date <= end:
            raise ValueError(f"a flow on {date:%Y-%m-%d} falls outside the period")
        weighted += amount * (end - date).days / days
    base = v0 + weighted
    if base <= 0:
        raise ValueError("Modified Dietz needs positive average capital")
    return (v1 - v0 - net) / base


def irr(dates, flows) -> float:
    """Annual money-weighted return, actual days / 365. Flows from the
    investor's side: paid in negative, received positive."""
    dates = pd.DatetimeIndex(pd.to_datetime(list(dates)))
    flows = np.asarray(list(flows), dtype=float)
    if len(dates) != len(flows) or len(flows) < 2:
        raise ValueError("an IRR needs at least two dated flows")
    if not (flows > 0).any() or not (flows < 0).any():
        raise ValueError("an IRR needs money both paid in and received")
    t = (dates - dates.min()).days.to_numpy() / 365.0

    def npv(r: float) -> float:
        return float(np.sum(flows / (1.0 + r) ** t))

    low, high = -0.9999, 10.0
    if npv(low) * npv(high) > 0:
        raise ValueError("no IRR between -100% and 1,000%")
    return float(brentq(npv, low, high, xtol=1e-12, maxiter=500))


def gross_from_net(net: pd.Series, fees: pd.Series, start_values: pd.Series) -> pd.Series:
    """Adds each period's fees back: gross = net + fees / start value."""
    return net + fees.reindex(net.index).fillna(0.0) / start_values.reindex(net.index)


def net_from_gross(gross: float, annual_fee: float, periods_per_year: int) -> float:
    """Takes a model fee off one period's gross return: (1 + gross) * (1 - fee)^(1/n) - 1."""
    return (1.0 + gross) * (1.0 - annual_fee) ** (1.0 / periods_per_year) - 1.0


def composite_return(returns: Sequence[float], weights: Sequence[float]) -> float:
    """Asset-weighted composite return: sum w_i r_i / sum w_i, where w_i is
    beginning value plus weighted flows."""
    r, w = np.asarray(returns, dtype=float), np.asarray(weights, dtype=float)
    if len(r) == 0 or w.sum() <= 0:
        raise ValueError("a composite needs at least one portfolio with positive assets")
    return float(np.sum(w * r) / w.sum())


def dispersion(returns: Sequence[float], weights: Sequence[float] | None = None) -> float:
    """Asset-weighted standard deviation of portfolio returns around the
    composite return, or the equal-weighted sample standard deviation
    when no weights are given."""
    r = np.asarray(returns, dtype=float)
    if weights is None:
        if len(r) < 2:
            return math.nan
        return float(np.std(r, ddof=1))
    w = np.asarray(weights, dtype=float) / np.sum(weights)
    centre = float(np.sum(w * r))
    return float(math.sqrt(np.sum(w * (r - centre) ** 2)))


def period_returns(index: pd.Series, freq: str = "ME") -> pd.Series:
    """Returns over each period from a total return index or adjusted
    price, using the last value in each period."""
    last = index.dropna().resample(freq).last()
    return last.pct_change().dropna()
