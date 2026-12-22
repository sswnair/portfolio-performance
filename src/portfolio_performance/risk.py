"""Risk and relative performance statistics from periodic returns.

All inputs are simple returns for equal periods, with `per_year` periods in
a year (4 for the quarterly returns in WSIB's reports). Statistics are
annualized as below.

    annualized return    prod(1 + r)^(per_year / n) - 1
    volatility           sample standard deviation * sqrt(per_year)
    active return        annualized fund return - annualized benchmark return
    tracking error       standard deviation of (r - b) * sqrt(per_year)
    information ratio    mean(r - b) * per_year / tracking error
    Sharpe ratio         mean(r - rf) * per_year / (standard deviation of (r - rf) * sqrt(per_year))
    Sortino ratio        mean(r - rf) * per_year / (downside deviation * sqrt(per_year)),
                         downside deviation = sqrt(mean(min(r - rf, 0)^2)) over all periods
    beta                 cov(r, b) / var(b)
    maximum drawdown     the largest fall from a peak in the growth of 1
    up capture           [prod(1 + r) over periods with b > 0]^(1/n_up) - 1, over the same for b
    down capture         the same over periods with b < 0

Sources: Sharpe (1966, 1994); Sortino and van der Meer (1991); Grinold and
Kahn, Active Portfolio Management (2000); Morningstar's upside and downside
capture ratio methodology.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def _aligned(*series: pd.Series) -> list[pd.Series]:
    frame = pd.concat(series, axis=1, join="inner").dropna()
    if frame.empty:
        raise ValueError("the series have no periods in common")
    return [frame.iloc[:, i] for i in range(frame.shape[1])]


def annual_return(r: pd.Series, per_year: int = 12) -> float:
    if len(r) == 0:
        return math.nan
    return float(np.prod(1 + r) ** (per_year / len(r)) - 1)


def volatility(r: pd.Series, per_year: int = 12) -> float:
    return float(r.std(ddof=1) * math.sqrt(per_year)) if len(r) > 1 else math.nan


def tracking_error(r: pd.Series, b: pd.Series, per_year: int = 12) -> float:
    r, b = _aligned(r, b)
    return volatility(r - b, per_year)


def information_ratio(r: pd.Series, b: pd.Series, per_year: int = 12) -> float:
    r, b = _aligned(r, b)
    te = tracking_error(r, b, per_year)
    return float((r - b).mean() * per_year / te) if te > 0 else math.nan


def sharpe(r: pd.Series, rf: pd.Series, per_year: int = 12) -> float:
    r, rf = _aligned(r, rf)
    excess = r - rf
    sd = excess.std(ddof=1)
    return float(excess.mean() * per_year / (sd * math.sqrt(per_year))) if sd > 0 else math.nan


def sortino(r: pd.Series, rf: pd.Series, per_year: int = 12) -> float:
    r, rf = _aligned(r, rf)
    excess = r - rf
    downside = math.sqrt(float(np.mean(np.minimum(excess, 0.0) ** 2)))
    return float(excess.mean() * per_year / (downside * math.sqrt(per_year))) if downside > 0 else math.nan


def beta(r: pd.Series, b: pd.Series) -> float:
    r, b = _aligned(r, b)
    var = b.var(ddof=1)
    return float(np.cov(r, b, ddof=1)[0, 1] / var) if var > 0 else math.nan


def max_drawdown(r: pd.Series) -> float:
    """The largest fall from a previous peak, as a negative number."""
    growth = np.concatenate([[1.0], np.cumprod(1 + r.to_numpy(dtype=float))])
    peaks = np.maximum.accumulate(growth)
    return float(np.min(growth / peaks - 1))


def _geometric_mean(x: pd.Series) -> float:
    return float(np.prod(1 + x) ** (1 / len(x)) - 1) if len(x) else math.nan


def capture(r: pd.Series, b: pd.Series, up: bool = True) -> float:
    r, b = _aligned(r, b)
    mask = b > 0 if up else b < 0
    if mask.sum() == 0:
        return math.nan
    return _geometric_mean(r[mask]) / _geometric_mean(b[mask])


def summary(r: pd.Series, b: pd.Series, rf: pd.Series, per_year: int = 12) -> dict:
    """Every statistic above for one fund against one benchmark."""
    r, b, rf = _aligned(r, b, rf)
    return {
        "months": len(r),
        "return": annual_return(r, per_year),
        "benchmark": annual_return(b, per_year),
        "active": annual_return(r, per_year) - annual_return(b, per_year),
        "volatility": volatility(r, per_year),
        "tracking_error": tracking_error(r, b, per_year),
        "information_ratio": information_ratio(r, b, per_year),
        "sharpe": sharpe(r, rf, per_year),
        "benchmark_sharpe": sharpe(b, rf, per_year),
        "sortino": sortino(r, rf, per_year),
        "beta": beta(r, b),
        "max_drawdown": max_drawdown(r),
        "benchmark_max_drawdown": max_drawdown(b),
        "up_capture": capture(r, b, up=True),
        "down_capture": capture(r, b, up=False),
        "hit_rate": float(((r - b) > 0).mean()),
    }


def rolling_active(r: pd.Series, b: pd.Series, months: int = 36, per_year: int = 12) -> pd.Series:
    """Annualized active return over each rolling window."""
    r, b = _aligned(r, b)
    growth_r = (1 + r).rolling(months).apply(np.prod, raw=True)
    growth_b = (1 + b).rolling(months).apply(np.prod, raw=True)
    return (growth_r ** (per_year / months) - growth_b ** (per_year / months)).dropna()


def alpha_t(r: pd.Series, b: pd.Series, rf: pd.Series, per_year: int = 12) -> tuple[float, float]:
    """Annualized alpha and its t-statistic from regressing excess fund
    returns on excess benchmark returns (ordinary least squares)."""
    r, b, rf = _aligned(r, b, rf)
    y, x = (r - rf).to_numpy(), (b - rf).to_numpy()
    X = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    n, k = X.shape
    sigma2 = resid @ resid / (n - k)
    cov = sigma2 * np.linalg.inv(X.T @ X)
    return float(coef[0] * per_year), float(coef[0] / math.sqrt(cov[0, 0]))
