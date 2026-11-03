"""Private equity measures from quarterly fund reports.

A fund report gives each fund's cumulative paid-in capital, cumulative
distributions and net asset value (NAV) at a quarter end. The cash flows in
a quarter are the changes in the cumulative figures. All flows are dated at
the quarter end, the only date the reports give.

Multiples
    TVPI = (distributions + NAV) / paid-in
    DPI  = distributions / paid-in
    RVPI = NAV / paid-in

IRR
    The rate that makes contributions, distributions and the final NAV worth
    zero today (actual days / 365). Point to point, the NAV at the start
    counts as money paid in on the start date.

Public market equivalents, with index level I_t and final date T
    KS-PME        (sum D_t I_T/I_t + NAV_T) / (sum C_t I_T/I_t)
                  Above 1 means the fund beat the index.
    Direct Alpha  the IRR of the flows carried forward to T at the index,
                  (D_t - C_t) I_T/I_t, with NAV_T at the end: the fund's
                  annual return over and above the index.
    Long-Nickels  the IRR the fund's flows would have earned in the index:
                  contributions buy the index, distributions sell it, and
                  what is left at T, sum (C_t - D_t) I_T/I_t, is the final
                  value. Fails when that value turns negative.
    PME+          scales every distribution by
                  lambda = (sum C_t I_T/I_t - NAV_T) / sum D_t I_T/I_t
                  so the index ends where the fund ends, and takes the IRR of
                  (-C_t, lambda D_t, NAV_T). Never fails the way Long-Nickels can.

Sources: Kaplan and Schoar (2005), "Private Equity Performance: Returns,
Persistence, and Capital Flows", Journal of Finance; Gredil, Griffiths and
Stucke (2014), "Benchmarking Private Equity: The Direct Alpha Method";
Long and Nickels (1996), "A Private Investment Benchmark"; Rouvinez
(2003), "Private Equity Benchmarking with PME+", Venture Capital Journal.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .returns import irr

PANEL_COLUMNS = ["quarter", "fund", "strategy", "initial_date", "committed", "paid_in", "unfunded", "nav", "distributed", "multiple", "irr"]


def multiples(paid_in: float, distributed: float, nav: float) -> dict:
    if paid_in <= 0:
        return {"tvpi": math.nan, "dpi": math.nan, "rvpi": math.nan}
    return {"tvpi": (distributed + nav) / paid_in, "dpi": distributed / paid_in, "rvpi": nav / paid_in}


def quarterly_flows(panel: pd.DataFrame) -> pd.DataFrame:
    """Contributions and distributions per fund and quarter, from the changes
    in the cumulative figures.

    A fund already in the first report has no flows before it: its NAV then
    is where its point-to-point history starts. A fund that first appears
    later brings everything paid in and distributed up to that report as
    flows in that quarter. A fund that drops out of the reports is taken
    to have been wound up at its last NAV in the next quarter.
    """
    first_report = panel["quarter"].min()
    last_report = panel["quarter"].max()
    rows = []
    for fund, group in panel.sort_values("quarter").groupby("fund", sort=False):
        previous = None
        for _, row in group.iterrows():
            if previous is None:
                if row["quarter"] == first_report:
                    contribution = distribution = 0.0
                    start = True
                else:
                    contribution, distribution, start = row["paid_in"], row["distributed"], False
            else:
                contribution = row["paid_in"] - previous["paid_in"]
                distribution = row["distributed"] - previous["distributed"]
                start = False
            rows.append({
                "fund": fund, "quarter": row["quarter"], "strategy": row["strategy"], "vintage": row.get("vintage", np.nan),
                "contribution": contribution, "distribution": distribution, "nav": row["nav"], "start": start, "wound_up": False,
            })
            previous = row
        if previous is not None and previous["quarter"] < last_report and previous["nav"] > 0:
            rows.append({
                "fund": fund, "quarter": previous["quarter"] + pd.offsets.QuarterEnd(1), "strategy": previous["strategy"],
                "vintage": previous.get("vintage", np.nan), "contribution": 0.0, "distribution": previous["nav"], "nav": 0.0,
                "start": False, "wound_up": True,
            })
    return pd.DataFrame(rows)


def group_flows(flows: pd.DataFrame) -> pd.DataFrame:
    """Flows and NAV summed by quarter, for a program or part of one.
    The start column holds the NAV of funds whose history starts that quarter."""
    out = flows.groupby("quarter").agg(contribution=("contribution", "sum"), distribution=("distribution", "sum"), nav=("nav", "sum"))
    out["start_nav"] = flows[flows["start"]].groupby("quarter")["nav"].sum().reindex(out.index).fillna(0.0)
    return out.sort_index()


def window_grouped(flows: pd.DataFrame, start, end) -> pd.DataFrame:
    """Flows summed by quarter for a point-to-point window: the NAV of every
    fund held at `start` counts as paid in at `start`, then the flows of the
    quarters after it, up to the NAV at `end`."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    at_start = flows[flows["quarter"] == start]
    if at_start.empty:
        raise ValueError(f"no fund is reported on {start:%Y-%m-%d}")
    inside = flows[(flows["quarter"] > start) & (flows["quarter"] <= end)]
    grouped = inside.groupby("quarter").agg(contribution=("contribution", "sum"), distribution=("distribution", "sum"), nav=("nav", "sum"))
    first = pd.DataFrame({"contribution": [0.0], "distribution": [0.0], "nav": [at_start["nav"].sum()]}, index=pd.DatetimeIndex([start], name="quarter"))
    out = pd.concat([first, grouped]).sort_index()
    out["start_nav"] = 0.0
    out.iloc[0, out.columns.get_loc("start_nav")] = at_start["nav"].sum()
    return out


def investor_flows(grouped: pd.DataFrame, end=None) -> pd.Series:
    """Signed flows from the investor's side, ending with the NAV at `end`:
    starting NAV and contributions negative, distributions positive."""
    end = pd.Timestamp(end) if end is not None else grouped.index.max()
    g = grouped.loc[:end]
    flows = -g["start_nav"] - g["contribution"] + g["distribution"]
    flows.iloc[-1] += g["nav"].iloc[-1]
    return flows


def flows_irr(grouped: pd.DataFrame, end=None) -> float:
    flows = investor_flows(grouped, end)
    return irr(flows.index, flows.to_numpy())


def _carry(index: pd.Series, dates: pd.DatetimeIndex, end: pd.Timestamp) -> np.ndarray:
    """I_T / I_t for each date."""
    levels = index.reindex(dates)
    if levels.isna().any():
        missing = ", ".join(f"{d:%Y-%m-%d}" for d in levels.index[levels.isna()])
        raise ValueError(f"the index has no level on {missing}")
    return float(index.loc[end]) / levels.to_numpy(dtype=float)


def _paid_received(grouped: pd.DataFrame, end) -> tuple[pd.DatetimeIndex, np.ndarray, np.ndarray, float]:
    end = pd.Timestamp(end) if end is not None else grouped.index.max()
    g = grouped.loc[:end]
    paid = (g["start_nav"] + g["contribution"]).to_numpy(dtype=float)
    received = g["distribution"].to_numpy(dtype=float)
    return g.index, paid, received, float(g["nav"].iloc[-1])


def ks_pme(grouped: pd.DataFrame, index: pd.Series, end=None) -> float:
    dates, paid, received, nav = _paid_received(grouped, end)
    carry = _carry(index, dates, dates[-1])
    invested = float(np.sum(paid * carry))
    return (float(np.sum(received * carry)) + nav) / invested if invested > 0 else math.nan


def direct_alpha(grouped: pd.DataFrame, index: pd.Series, end=None) -> float:
    dates, paid, received, nav = _paid_received(grouped, end)
    carry = _carry(index, dates, dates[-1])
    flows = (received - paid) * carry
    flows[-1] += nav
    return irr(dates, flows)


def long_nickels(grouped: pd.DataFrame, index: pd.Series, end=None) -> float:
    dates, paid, received, nav = _paid_received(grouped, end)
    carry = _carry(index, dates, dates[-1])
    final = float(np.sum((paid - received) * carry))
    if final <= 0:
        return math.nan
    flows = received - paid
    flows[-1] += final
    return irr(dates, flows)


def pme_plus(grouped: pd.DataFrame, index: pd.Series, end=None) -> float:
    dates, paid, received, nav = _paid_received(grouped, end)
    carry = _carry(index, dates, dates[-1])
    out = float(np.sum(received * carry))
    if out <= 0:
        return math.nan
    scale = (float(np.sum(paid * carry)) - nav) / out
    flows = scale * received - paid
    flows[-1] += nav
    return irr(dates, flows)


def program_returns(grouped: pd.DataFrame) -> pd.Series:
    """Quarterly Modified Dietz returns of a program, with flows in the
    middle of each quarter (weight one half) since the reports give no
    dates. A fund's starting NAV counts as money coming in at the start."""
    out = {}
    prev_nav = None
    for quarter, row in grouped.iterrows():
        if prev_nav is not None:
            begin = prev_nav + row["start_nav"]
            net = row["contribution"] - row["distribution"]
            base = begin + 0.5 * net
            if base > 0:
                out[quarter] = (row["nav"] - begin - net) / base
        prev_nav = row["nav"]
    return pd.Series(out, name="return")


def reported_j_curve(panel: pd.DataFrame, step: float = 0.5) -> pd.DataFrame:
    """Median, lower and upper quartile of reported since-inception IRR and
    TVPI by fund age, in steps of `step` years, across every fund and report."""
    data = panel.dropna(subset=["initial_date"]).copy()
    data["age"] = (data["quarter"] - data["initial_date"]).dt.days / 365.25
    data = data[data["age"] >= 0]
    data["bucket"] = (np.floor(data["age"] / step) * step + step).round(2)
    data["tvpi"] = (data["distributed"] + data["nav"]) / data["paid_in"].where(data["paid_in"] > 0)
    out = data.groupby("bucket").agg(
        observations=("irr", "size"),
        irr_median=("irr", "median"), irr_q1=("irr", lambda s: s.quantile(0.25)), irr_q3=("irr", lambda s: s.quantile(0.75)),
        tvpi_median=("tvpi", "median"),
    )
    return out


def quartile_breaks(values: pd.Series, groups: pd.Series) -> pd.DataFrame:
    """Lower quartile, median and upper quartile of `values` within each group."""
    frame = pd.DataFrame({"value": values, "group": groups}).dropna()
    out = frame.groupby("group")["value"].quantile([0.25, 0.5, 0.75]).unstack()
    out.columns = ["q1", "median", "q3"]
    out["funds"] = frame.groupby("group").size()
    return out


def quartile_rank(value: float, breaks: pd.Series) -> int | None:
    """1 for the top quartile through 4 for the bottom, against breakpoints
    q1 (25th percentile), median and q3 (75th percentile)."""
    if value is None or math.isnan(value) or breaks is None:
        return None
    if value >= breaks["q3"]:
        return 1
    if value >= breaks["median"]:
        return 2
    if value >= breaks["q1"]:
        return 3
    return 4
