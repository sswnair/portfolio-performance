"""Did each manager add value after fees?

Each mutual fund's monthly dollar return, which is already net of the
fund's expenses, is compared with its index: the risk statistics in
`risk`, the alpha and its t-statistic, the active return over rolling
three-year windows, and a returns-based style analysis that shows what
the fund behaved like. Currency is left out on purpose: the managers do
not choose the fund's currency exposure.
"""

from __future__ import annotations

import dataclasses

import pandas as pd

from . import risk
from .style import rolling_style, style_weights
from .totalfund import SLEEVES

STYLES = {
    "IVW": "US large growth", "IVE": "US large value", "IJH": "US mid cap", "IWM": "US small cap",
    "EFA": "Developed ex US", "EEM": "Emerging markets", "BIL": "T-bills", "SHY": "Treasuries 1-3y",
    "IEF": "Treasuries 7-10y", "TLT": "Treasuries 20y+", "LQD": "Investment grade credit",
    "HYG": "High yield", "MBB": "Mortgage-backed",
}
ROLLING_MONTHS = 36


@dataclasses.dataclass
class Manager:
    sleeve: str
    fund: str
    benchmark: str
    stats: dict
    alpha: float
    alpha_t: float
    rolling: pd.Series
    style: pd.Series
    style_r2: float
    style_drift: pd.DataFrame
    first_month: pd.Timestamp
    last_month: pd.Timestamp


def evaluate(monthly: pd.DataFrame, tbill: pd.Series, start=None, end=None) -> list[Manager]:
    """Every sleeve's manager against its index over the months from start
    to end. tbill is the 3-month bill rate in percent a year by month."""
    rf = (tbill / 100 / 12).rename("rf")
    data = monthly.loc[start:end]
    styles = data[list(STYLES)].dropna()
    out = []
    for sleeve, row in SLEEVES.iterrows():
        r, b = data[row["manager"]].dropna(), data[row["benchmark"]].dropna()
        common = r.index.intersection(b.index).intersection(rf.index)
        r, b, f = r.loc[common], b.loc[common], rf.loc[common]
        alpha, t = risk.alpha_t(r, b, f)
        weights, r2 = style_weights(r, styles)
        out.append(Manager(
            sleeve=sleeve, fund=row["manager"], benchmark=row["benchmark"], stats=risk.summary(r, b, f),
            alpha=alpha, alpha_t=t, rolling=risk.rolling_active(r, b, ROLLING_MONTHS), style=weights, style_r2=r2,
            style_drift=rolling_style(r, styles, ROLLING_MONTHS), first_month=common[0], last_month=common[-1],
        ))
    return out


def stats_table(managers: list[Manager]) -> pd.DataFrame:
    rows = {m.sleeve: {**m.stats, "alpha": m.alpha, "alpha_t": m.alpha_t, "style_r2": m.style_r2} for m in managers}
    return pd.DataFrame(rows).T
