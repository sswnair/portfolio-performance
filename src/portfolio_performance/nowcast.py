"""A daily estimate of the CTF's value since its last quarterly report.

    value(t) = sum over asset classes of exposure_i x growth_i(t)

    exposure_i  the class's market value in the latest report, with the cash
                that the overlay invests in futures counted where it is
                invested: WSIB's weight with overlay less its weight without,
                times the fund, is added to each class.
    growth_i    for public equity, fixed income and cash, the total return
                of an index fund from the quarter end to day t:
                    public equity   iShares MSCI ACWI ETF (ACWI)
                    fixed income    iShares Core Total USD Bond Market ETF
                                    (IUSB), which tracks the Bloomberg US
                                    Universal index, WSIB's benchmark
                    cash            SPDR Bloomberg 1-3 Month T-Bill ETF (BIL)
                for private equity, real estate, tangible assets and
                innovation, 1: they stay at their last reported value.

WSIB reports private markets with the latest valuation known plus cash
flows, so their next marks arrive a quarter late. The estimate leaves them
flat until the next report and says so. It is tested two ways: against
every reported quarter, and against WSIB's own month-end totals, which hold
private markets at their latest valuation in the same way. Neither check
counts benefit payments and contributions, which run at about minus 0.1% of
the fund a month.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

from .ctf import ASSET_CLASSES, PRIVATE, CTF

PROXY = {"Public Equity": "ACWI", "Fixed Income": "IUSB", "Cash": "BIL"}


@dataclasses.dataclass
class Estimate:
    base: pd.Timestamp
    as_of: pd.Timestamp
    base_value: float
    value: float
    by_class: pd.DataFrame
    path: pd.Series

    @property
    def change(self) -> float:
        return self.value / self.base_value - 1


def exposures(ctf: CTF, quarter, allocation: pd.DataFrame) -> pd.Series:
    """Each class's market value at a quarter end with the overlay moved to
    where it is invested. The reported weights have one decimal, so each
    class gains the difference of its two rounded weights times the fund,
    and cash gives up the sum, which keeps the total exact."""
    quarter = pd.Timestamp(quarter)
    total = float(ctf.values.loc[quarter])
    mv = ctf.market_values.loc[quarter, list(ASSET_CLASSES)]
    alloc = allocation[pd.to_datetime(allocation["quarter"]) == quarter].set_index("asset_class").reindex(list(ASSET_CLASSES))
    shift = (alloc["weight_with_overlay"].fillna(0) - alloc["weight"].fillna(0)) * total
    shift["Cash"] = -float(shift.drop("Cash").sum())
    return mv + shift


def growth(daily: pd.DataFrame, start, end) -> pd.Series:
    """Each index fund's total return growth over the trading days after
    `start` up to and including `end`."""
    part = daily.loc[(daily.index > pd.Timestamp(start)) & (daily.index <= pd.Timestamp(end))]
    return (1 + part).prod()


def estimate(ctf: CTF, daily: pd.DataFrame, allocation: pd.DataFrame, as_of=None) -> Estimate:
    """The fund's estimated value from the latest report to `as_of` (the last
    trading day in the prices by default), and the path in between."""
    base = ctf.quarters[-1]
    as_of = pd.Timestamp(as_of) if as_of is not None else daily.index.max()
    if as_of <= base:
        raise ValueError(f"no prices after the latest report ({base:%Y-%m-%d})")
    exp = exposures(ctf, base, allocation)
    days = daily.loc[(daily.index > base) & (daily.index <= as_of)]
    cumulative = (1 + days).cumprod()
    path = pd.Series(float(exp[[c for c in ASSET_CLASSES if c not in PROXY]].sum()), index=days.index)
    for cls, ticker in PROXY.items():
        path = path + exp[cls] * cumulative[ticker]
    g = growth(daily, base, as_of)
    rows = []
    for cls in ASSET_CLASSES:
        ticker = PROXY.get(cls)
        factor = float(g[ticker]) if ticker else 1.0
        rows.append({"asset_class": cls, "exposure": float(exp[cls]), "proxy": ticker or "held at last value",
                     "change": factor - 1, "value": float(exp[cls]) * factor})
    by_class = pd.DataFrame(rows).set_index("asset_class")
    return Estimate(base=base, as_of=pd.Timestamp(days.index.max()), base_value=float(ctf.values.loc[base]),
                    value=float(by_class["value"].sum()), by_class=by_class, path=path)


def quarter_backtest(ctf: CTF, daily: pd.DataFrame, allocation: pd.DataFrame) -> pd.DataFrame:
    """Each quarter's estimate, made from the report before it, against the
    return WSIB reported; and the same split into the part the index funds
    stand in for and the private markets, which the estimate holds flat."""
    rows = []
    for before, q in zip(ctf.quarters, ctf.quarters[1:]):
        if daily.index.min() > before or daily.index.max() < q:
            continue
        exp = exposures(ctf, before, allocation)
        total = float(ctf.values.loc[before])
        g = growth(daily, before, q)
        estimate = sum(exp[c] * (float(g[t]) - 1) for c, t in PROXY.items()) / total
        w = ctf.weights.loc[before]
        r = ctf.returns.loc[q]
        public = sum(float(w[c] * r[c]) for c in PROXY) + (0.0 if pd.isna(r["Overlay"]) else float(r["Overlay"]))
        private = sum(float(w[c] * r[c]) for c in PRIVATE if not pd.isna(r[c]))
        reported = float(ctf.total.loc[q, "fund"])
        rows.append({"quarter": q, "reported": reported, "estimate": estimate, "error": estimate - reported,
                     "public_reported": public, "public_estimate": estimate, "public_error": estimate - public,
                     "private_left_out": private})
    return pd.DataFrame(rows).set_index("quarter")


def proxy_check(ctf: CTF, daily: pd.DataFrame) -> pd.DataFrame:
    """Each quarter, every index fund's return against the benchmark WSIB
    reports for the class it stands in for."""
    rows = []
    starts = [q - pd.offsets.QuarterEnd(1) for q in ctf.quarters]
    for start, q in zip(starts, ctf.quarters):
        if daily.index.min() > start or daily.index.max() < q:
            continue
        g = growth(daily, start, q)
        for cls, ticker in PROXY.items():
            rows.append({"quarter": q, "asset_class": cls, "proxy": ticker, "proxy_return": float(g[ticker]) - 1,
                         "benchmark": float(ctf.benchmarks.loc[q, cls])})
    out = pd.DataFrame(rows)
    out["difference"] = out["proxy_return"] - out["benchmark"]
    return out


def monthly_check(ctf: CTF, daily: pd.DataFrame, allocation: pd.DataFrame, monthly: pd.DataFrame,
                  flagged: pd.DataFrame | None = None) -> pd.DataFrame:
    """WSIB's month-end totals against the estimate for the same day, made
    from the latest quarterly report before the month. Months WSIB's own
    figures cannot be trusted for (see data.check_monthly) are left out."""
    totals = monthly[monthly["plan"] == "Total"].copy()
    totals["month"] = pd.to_datetime(totals["month"])
    totals = totals.set_index("month")["market_value"].sort_index()
    skip = set(pd.to_datetime(flagged["month"])) if flagged is not None and len(flagged) else set()
    rows = []
    for month, reported in totals.items():
        bases = [q for q in ctf.quarters if q < month]
        if not bases or month in skip:
            continue
        base = bases[-1]
        days = daily.loc[(daily.index > base) & (daily.index <= month)]
        if daily.index.min() > base or days.empty or days.index.max() < month - pd.offsets.BDay(3):
            continue
        exp = exposures(ctf, base, allocation)
        g = growth(daily, base, month)
        value = float(sum(exp[c] * (float(g[PROXY[c]]) if c in PROXY else 1.0) for c in ASSET_CLASSES))
        rows.append({"month": month, "base": base, "months_since_report": (month.year - base.year) * 12 + month.month - base.month,
                     "reported": float(reported), "estimate": value, "difference": value / float(reported) - 1})
    return pd.DataFrame(rows).set_index("month") if rows else pd.DataFrame(columns=["base", "reported", "estimate", "difference"])


def summary(errors: pd.Series) -> dict:
    """Average error, its spread and the largest miss."""
    errors = errors.dropna()
    return {"count": int(len(errors)), "mean": float(errors.mean()) if len(errors) else np.nan,
            "mean_abs": float(errors.abs().mean()) if len(errors) else np.nan,
            "std": float(errors.std(ddof=1)) if len(errors) > 1 else np.nan,
            "worst": float(errors.loc[errors.abs().idxmax()]) if len(errors) else np.nan}
