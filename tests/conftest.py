"""Made-up market data for the tests, so they run without a download."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from portfolio_performance.sources import TICKERS


def synthetic_monthly(start="2015-01-31", months=96, seed=3) -> pd.DataFrame:
    """Monthly dollar returns for every ticker the project uses."""
    rng = np.random.default_rng(seed)
    index = pd.date_range(start, periods=months, freq="ME")
    market = rng.normal(0.007, 0.04, months)
    columns = {}
    for k, ticker in enumerate(TICKERS):
        bond_like = ticker in ("PTTRX", "AGG", "BIL", "SHY", "IEF", "TLT", "LQD", "HYG", "MBB")
        beta = 0.1 if bond_like else 1.0
        noise = 0.008 if bond_like else 0.015
        drift = 0.003 if bond_like else 0.0
        columns[ticker] = drift + beta * market + rng.normal(0, noise, months)
    frame = pd.DataFrame(columns, index=index)
    frame.index.name = "month"
    return frame


def synthetic_rates(start="2014-12-31", months=97, seed=4):
    rng = np.random.default_rng(seed)
    index = pd.date_range(start, periods=months, freq="ME")
    fx = pd.Series(1.15 * np.exp(np.cumsum(rng.normal(0, 0.02, months))), index=index, name="usd_per_eur")
    tbill = pd.Series(np.linspace(0.1, 4.5, months), index=index, name="TB3MS")
    deposit = pd.Series(np.linspace(-0.5, 2.0, months), index=index, name="DFR")
    return fx, tbill, deposit


@pytest.fixture
def market():
    monthly = synthetic_monthly()
    fx, tbill, deposit = synthetic_rates()
    return monthly, fx, tbill, deposit


def synthetic_panel(first="2019-06-30", last="2026-06-30", funds=36, seed=11) -> pd.DataFrame:
    """Quarterly reports for made-up funds whose cash flows follow a simple
    model: called over four years, growing about 3% a quarter, paid out
    from year five."""
    rng = np.random.default_rng(seed)
    quarters = pd.date_range(first, last, freq="QE")
    strategies = ["Buyout", "Venture Capital", "Growth Equity", "Distressed Debt"]
    rows = []
    for f in range(funds):
        start = pd.Timestamp(year=2012 + f % 13, month=1 + (f * 5) % 12, day=1)
        committed = float(rng.integers(50, 300)) * 1e6
        growth = 0.02 + 0.02 * rng.random()
        paid = dist = nav = 0.0
        q = pd.Timestamp(start) + pd.offsets.QuarterEnd(0)
        while q <= quarters[-1]:
            age = (q - start).days / 365.25
            call = committed * 0.07 if age < 4 and paid < committed else 0.0
            nav = nav * (1 + growth + rng.normal(0, 0.03)) + call
            out = nav * 0.08 if age >= 5 else 0.0
            nav -= out
            paid += call
            dist += out
            if q >= quarters[0] and paid > 0:
                tv = dist + nav
                rows.append({"quarter": q, "fund": f"Fund {f:02d}", "strategy": strategies[f % 4], "initial_date": start,
                             "committed": committed, "paid_in": paid, "unfunded": committed - paid, "nav": nav,
                             "distributed": dist, "multiple": tv / paid, "irr": np.nan})
            q = q + pd.offsets.QuarterEnd(1)
    panel = pd.DataFrame(rows)
    panel["irr"] = (panel["multiple"] - 1) / ((panel["quarter"] - panel["initial_date"]).dt.days / 365.25).clip(lower=0.5)
    return panel
