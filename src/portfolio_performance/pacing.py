"""Private equity cash flow forecasts and commitment pacing.

Takahashi-Alexander model, one commitment CC, in years t = 1, 2, ...
    contributions   C_t   = RC_t (CC - PIC_t),  PIC_t = paid in before year t
    distributions   D_t   = RD_t NAV_t-1 (1 + G),  RD_t = min(max(Y, (t / L)^B), 1)
    NAV             NAV_t = NAV_t-1 (1 + G) + C_t - D_t
    RC_t is the rate of contribution (for buyouts 25% in the first year and
    50% of what is left in each year after), G the growth of NAV, L the
    fund's life, B the bow that sets how late distributions come and Y a
    floor on the distribution rate.

The model is fitted to WSIB's own funds and then asked one question about
the year ahead: how much will the funds in the latest report call and
distribute? It is first tested the same way on a year that has already
happened, fitted only on the reports before it.

Denominator effect
    When public markets fall, private equity becomes a bigger share of the
    fund without anyone buying it, because its value falls less, and later,
    in the reported numbers. pe_weights and fiscal_years show what that did
    to WSIB's own fund in 2022.

Source: Takahashi, D. and Alexander, S. (2002), "Illiquid Alternative Asset
Fund Modeling", Journal of Portfolio Management 28(2).
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd


@dataclasses.dataclass(frozen=True)
class Params:
    """Defaults are the paper's buyout parameters."""

    contribution_rates: tuple[float, ...] = (0.25, 0.50)
    growth: float = 0.13
    life: float = 12.0
    bow: float = 2.5
    yield_rate: float = 0.0


def distribution_rate(t: int, p: Params) -> float:
    return min(max(p.yield_rate, (t / p.life) ** p.bow), 1.0)


def project_commitment(commitment: float, p: Params, years: int) -> pd.DataFrame:
    """Contributions, distributions and NAV of one commitment, year by year."""
    paid_in = nav = distributed = 0.0
    rows = []
    for t in range(1, years + 1):
        rate = p.contribution_rates[min(t - 1, len(p.contribution_rates) - 1)]
        contribution = rate * (commitment - paid_in)
        grown = nav * (1 + p.growth)
        distribution = distribution_rate(t, p) * grown
        nav = grown + contribution - distribution
        paid_in += contribution
        distributed += distribution
        rows.append({"year": t, "contribution": contribution, "distribution": distribution, "nav": nav,
                     "paid_in": paid_in, "distributed": distributed, "unfunded": commitment - paid_in})
    return pd.DataFrame(rows).set_index("year")


def project_program(commitments: dict[int, float], p: Params, years: int) -> pd.DataFrame:
    """Sum of every vintage's projection, by year of the program (vintage 1
    commits at the start of year 1)."""
    total = pd.DataFrame(0.0, index=pd.RangeIndex(1, years + 1, name="year"), columns=["contribution", "distribution", "nav", "unfunded"])
    for vintage, amount in commitments.items():
        if amount <= 0 or vintage > years:
            continue
        one = project_commitment(amount, p, years - vintage + 1)
        one.index = one.index + vintage - 1
        total.loc[one.index, ["contribution", "distribution", "nav", "unfunded"]] += one[["contribution", "distribution", "nav", "unfunded"]].to_numpy()
    return total


# ---------------------------------------------------------------------------
# Fitting the model to reported funds

def profile(panel: pd.DataFrame, max_age: int = 20, min_observations: int = 10) -> pd.DataFrame:
    """Median paid-in share of commitment, DPI and RVPI by year of fund life,
    across every fund in every report. A fund aged 2.3 years counts in year 3.
    Twenty years covers the whole life of nearly every fund in the WSIB reports."""
    data = panel.dropna(subset=["initial_date"]).copy()
    data = data[(data["committed"] > 0) & (data["paid_in"] > 0)]
    age = (pd.to_datetime(data["quarter"]) - pd.to_datetime(data["initial_date"])).dt.days / 365.25
    data["year"] = np.ceil(age).clip(lower=1).astype(int)
    data = data[data["year"] <= max_age]
    data["called"] = (data["paid_in"] / data["committed"]).clip(upper=1.5)
    data["dpi"] = data["distributed"] / data["paid_in"]
    data["rvpi"] = data["nav"] / data["paid_in"]
    out = data.groupby("year").agg(observations=("called", "size"), called=("called", "median"), dpi=("dpi", "median"), rvpi=("rvpi", "median"))
    return out[out["observations"] >= min_observations]


def model_profile(p: Params, years: int) -> pd.DataFrame:
    one = project_commitment(1.0, p, years)
    return pd.DataFrame({"called": one["paid_in"], "dpi": one["distributed"] / one["paid_in"], "rvpi": one["nav"] / one["paid_in"]})


def fit(observed: pd.DataFrame) -> Params:
    """The contribution rates, bow, growth and fund life that bring the
    model's called share, DPI and RVPI closest to the observed medians
    (least squares, each year and measure weighted equally)."""
    from scipy.optimize import minimize

    years = int(observed.index.max())

    def loss(x):
        p = Params(contribution_rates=(x[0], x[1]), growth=x[3], life=x[4], bow=x[2])
        model = model_profile(p, years).loc[observed.index]
        return float(((model[["called", "dpi", "rvpi"]] - observed[["called", "dpi", "rvpi"]]) ** 2).to_numpy().sum())

    start = np.array([0.25, 0.5, 2.5, 0.10, 12.0])
    bounds = [(0.05, 0.9), (0.05, 0.95), (0.3, 8.0), (-0.05, 0.35), (6.0, 25.0)]
    result = minimize(loss, start, method="L-BFGS-B", bounds=bounds)
    x = result.x
    return Params(contribution_rates=(float(x[0]), float(x[1])), growth=float(x[3]), life=float(x[4]), bow=float(x[2]))


# ---------------------------------------------------------------------------
# WSIB's private equity weight

RANGE = 0.05  # the policy's range around the private equity target, both policies


def _annual(annual: pd.DataFrame, item: str, date) -> float:
    rows = annual[(annual["item"] == item) & (pd.to_datetime(annual["date"]) == pd.Timestamp(date))]
    if rows.empty:
        raise ValueError(f"the annual reference has no {item} for {pd.Timestamp(date):%Y-%m-%d}")
    value = float(rows["value"].iloc[0])
    return value * 1e6 if rows["unit"].iloc[0] == "usd_m" else value


def june_values(annual: pd.DataFrame) -> pd.DataFrame:
    """Private equity and the whole CTF at each June 30 in the annual
    reports, from the audited statements. June 2021 is not in a statement
    the reports give; its private equity is June 2022's less the change the
    FY2022 report states."""
    rows = []
    for year in (2022, 2023):
        june = pd.Timestamp(year=year, month=6, day=30)
        rows.append({"date": june, "private_equity": _annual(annual, "ctf_private_equity", june),
                     "fund": _annual(annual, "ctf_position", june)})
    first = pd.Timestamp("2021-06-30")
    rows.insert(0, {"date": first,
                    "private_equity": rows[0]["private_equity"] - _annual(annual, "private_equity_change_from_year_before", "2022-06-30"),
                    "fund": _annual(annual, "ctf_position", first)})
    out = pd.DataFrame(rows).set_index("date")
    out["weight"] = out["private_equity"] / out["fund"]
    out["basis"] = "annual report (audited)"
    return out


def pe_weights(weights: pd.Series, values: pd.Series, annual: pd.DataFrame, targets) -> pd.DataFrame:
    """Private equity's share of the CTF at each June 30 from 2021 to 2023
    and at each quarter end in the quarterly reports, with the target in
    force and the policy range around it.

    The two sources value private markets differently. The audited June
    figures carry valuations as of June 30; the quarterly reports carry the
    latest valuation known plus cash flows, which for June is usually
    March's."""
    out = june_values(annual)[["weight", "basis"]]
    quarterly = pd.DataFrame({"weight": weights, "basis": "quarterly report"})
    out = pd.concat([out, quarterly])
    def target(date):
        try:
            return float(targets(date)["Private Equity"])
        except ValueError:  # before the April 2022 policy, whose targets the reports give
            return np.nan

    out["target"] = [target(d) for d in out.index]
    out["low"], out["high"] = out["target"] - RANGE, out["target"] + RANGE
    out.index.name = "date"
    return out.join(values.rename("fund"))


def fiscal_years(annual: pd.DataFrame) -> pd.DataFrame:
    """What happened to private equity's weight in the years to June 2022
    and June 2023. The weight it would have drifted to with no money moving,
    w (1 + r_pe) / (1 + r_fund), against where it ended, and the money WSIB
    moved between asset classes. Returns are WSIB's: private markets for the
    year to March, a quarter behind."""
    weights = june_values(annual)["weight"]
    rows = []
    for year in (2022, 2023):
        june = pd.Timestamp(year=year, month=6, day=30)
        start = weights.loc[pd.Timestamp(year=year - 1, month=6, day=30)]
        r_pe = _annual(annual, "return_private_equity", june)
        r_fund = _annual(annual, "return_total", june)
        rows.append({
            "year": year, "start_weight": start, "end_weight": weights.loc[june],
            "pe_return": r_pe, "public_equity_return": _annual(annual, "return_public_equity", june),
            "fixed_income_return": _annual(annual, "return_fixed_income", june), "fund_return": r_fund,
            "drift_weight": start * (1 + r_pe) / (1 + r_fund),
            "moved_out_of_public_equity": -_annual(annual, "transfers_public_equity", june),
            "moved_into_fixed_income": _annual(annual, "transfers_fixed_income", june),
            "moved_into_alternatives": _annual(annual, "transfers_alternatives", june),
            "net_withdrawn": -_annual(annual, "net_withdrawn", june),
        })
    return pd.DataFrame(rows).set_index("year")


# ---------------------------------------------------------------------------
# The model's year ahead, and a test of it on a year already reported

def year_of_life(age_years: pd.Series) -> pd.Series:
    """A fund 2.3 years old is in year 3 of its life."""
    return np.floor(age_years).astype(int) + 1


def forecast_year(funds: pd.DataFrame, p: Params) -> pd.DataFrame:
    """Each fund's calls and distributions over the next year under the
    model: the contribution rate of its year of life times what is left to
    call, and the distribution rate times its NAV grown for a year. funds
    needs the quarter, initial_date, unfunded and nav of each fund."""
    age = (pd.to_datetime(funds["quarter"]) - pd.to_datetime(funds["initial_date"])).dt.days / 365.25
    # A fund with no investment date yet has called nothing: it is in its first year.
    t = year_of_life(age.fillna(0).clip(lower=0))
    rates = np.array(p.contribution_rates)
    rc = rates[np.minimum(t.to_numpy() - 1, len(rates) - 1)]
    rd = np.array([distribution_rate(int(x), p) for x in t])
    out = funds.copy()
    out["calls"] = rc * funds["unfunded"].clip(lower=0).to_numpy()
    out["distributions"] = rd * funds["nav"].clip(lower=0).to_numpy() * (1 + p.growth)
    return out


def model_check(panel: pd.DataFrame, cutoff=None) -> dict:
    """Fits the model on the reports up to `cutoff` (a year before the last
    report by default) and compares what it expected the funds then held to
    call and distribute over the next four quarters with what the reports
    show they did."""
    panel = panel.copy()
    panel["quarter"] = pd.to_datetime(panel["quarter"])
    last = panel["quarter"].max()
    cutoff = pd.Timestamp(cutoff) if cutoff is not None else last - pd.offsets.QuarterEnd(4)
    end = cutoff + pd.offsets.QuarterEnd(4)
    if end > last:
        raise ValueError(f"the reports stop at {last:%b %Y}, before {end:%b %Y}")
    params = fit(profile(panel[panel["quarter"] <= cutoff]))
    start = panel[panel["quarter"] == cutoff]
    later = panel[panel["quarter"] == end].set_index("fund")
    expected = forecast_year(start, params)
    common = start["fund"].isin(later.index)
    actual_calls = float((later.loc[start.loc[common, "fund"], "paid_in"].to_numpy() - start.loc[common, "paid_in"].to_numpy()).clip(min=0).sum())
    actual_dist = float((later.loc[start.loc[common, "fund"], "distributed"].to_numpy() - start.loc[common, "distributed"].to_numpy()).clip(min=0).sum())
    return {"cutoff": cutoff, "end": end, "params": params, "funds": int(len(start)), "matched": int(common.sum()),
            "expected_calls": float(expected.loc[common, "calls"].sum()), "actual_calls": actual_calls,
            "expected_distributions": float(expected.loc[common, "distributions"].sum()), "actual_distributions": actual_dist}


def year_ahead(panel: pd.DataFrame, params: Params) -> dict:
    """The model's calls and distributions over the year after the latest
    report, for the funds in it."""
    panel = panel.copy()
    panel["quarter"] = pd.to_datetime(panel["quarter"])
    last = panel["quarter"].max()
    funds = panel[panel["quarter"] == last]
    expected = forecast_year(funds, params)
    return {"as_of": last, "funds": int(len(funds)), "nav": float(funds["nav"].sum()), "unfunded": float(funds["unfunded"].sum()),
            "calls": float(expected["calls"].sum()), "distributions": float(expected["distributions"].sum())}
