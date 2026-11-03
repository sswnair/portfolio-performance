"""Private equity cash flow forecasts and commitment pacing.

Takahashi-Alexander model, one commitment CC, in years t = 1, 2, ...
    contributions   C_t   = RC_t (CC - PIC_t),  PIC_t = paid in before year t
    distributions   D_t   = RD_t NAV_t-1 (1 + G),  RD_t = min(max(Y, (t / L)^B), 1)
    NAV             NAV_t = NAV_t-1 (1 + G) + C_t - D_t
    RC_t is the rate of contribution (for buyouts 25% in the first year and
    50% of what is left in each year after), G the growth of NAV, L the
    fund's life, B the bow that sets how late distributions come and Y a
    floor on the distribution rate.

Pacing
    A fund commits the same share k of its total assets to new private
    equity funds every year. Public assets earn a steady return, pay the
    contributions and receive the distributions. k is solved so that private
    equity settles at its target share of the fund; the path shows how long
    it takes to get there. Solving k to reach the target in an early year
    instead overshoots later, because the early vintages keep drawing and
    growing after it.

Denominator effect
    When public markets fall, private equity becomes a bigger share of the
    fund without anyone buying it, because its value falls less (and later)
    in the reported numbers.

Source: Takahashi, D. and Alexander, S. (2002), "Illiquid Alternative Asset
Fund Modeling", Journal of Portfolio Management 28(2).
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
from scipy.optimize import brentq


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


@dataclasses.dataclass(frozen=True)
class Fund:
    """A pension fund that is building a private equity program."""

    assets: float
    target: float
    public_return: float = 0.06
    years: int = 15


def simulate(fund: Fund, share: float, p: Params, shock_year: int | None = None, shock: float = 0.0,
             pe_shock: float = 0.0, pause_years: int = 0) -> pd.DataFrame:
    """Year by year: at the start of each year the fund commits `share` of
    its total assets; every vintage then follows the model, and public
    assets earn `public_return`, pay the contributions and receive the
    distributions. At the end of `shock_year`, public assets fall by
    `shock` and private equity NAV by `pe_shock`, and the fund then makes
    no new commitments for `pause_years` years."""
    def share_in(year: int) -> float:
        paused = shock_year is not None and shock_year < year <= shock_year + pause_years
        return 0.0 if paused else share
    public = fund.assets
    vintages: list[dict] = []
    rows = []
    for year in range(1, fund.years + 1):
        total = public + sum(v["nav"] for v in vintages)
        commitment = share_in(year) * total
        vintages.append({"commitment": commitment, "paid_in": 0.0, "nav": 0.0, "age": 0})
        contributions = distributions = 0.0
        for v in vintages:
            v["age"] += 1
            rate = p.contribution_rates[min(v["age"] - 1, len(p.contribution_rates) - 1)]
            contribution = rate * (v["commitment"] - v["paid_in"])
            grown = v["nav"] * (1 + p.growth)
            distribution = distribution_rate(v["age"], p) * grown
            v["nav"] = grown + contribution - distribution
            v["paid_in"] += contribution
            contributions += contribution
            distributions += distribution
        public = public * (1 + fund.public_return) - contributions + distributions
        if shock_year is not None and year == shock_year:
            public *= 1 - shock
            for v in vintages:
                v["nav"] *= 1 - pe_shock
        nav = sum(v["nav"] for v in vintages)
        unfunded = sum(v["commitment"] - v["paid_in"] for v in vintages)
        total = public + nav
        rows.append({"year": year, "commitment": commitment, "contribution": contributions, "distribution": distributions,
                     "pe_nav": nav, "unfunded": unfunded, "public": public, "total": total, "pe_share": nav / total,
                     "unfunded_share": unfunded / total})
    return pd.DataFrame(rows).set_index("year")


def solve_share(fund: Fund, p: Params, reach_year: int | None = None) -> float:
    """The yearly commitment, as a share of total assets, that puts private
    equity at its target share of the fund in `reach_year` (default: the
    last year simulated, where the program has settled)."""
    year = reach_year or fund.years

    def gap(share: float) -> float:
        return float(simulate(fund, share, p).loc[year, "pe_share"]) - fund.target

    return float(brentq(gap, 1e-6, 0.9, xtol=1e-10))


def first_year_at(path: pd.DataFrame, target: float, tolerance: float = 0.005, after: int = 0, from_above: bool = False) -> int | None:
    """The first year after `after` when private equity reaches its target:
    within `tolerance` below it on the way up, or within `tolerance` above
    it on the way down after a fall in public markets."""
    later = path.loc[after + 1:, "pe_share"]
    near = later.index[later <= target + tolerance] if from_above else later.index[later >= target - tolerance]
    return int(near[0]) if len(near) else None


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
