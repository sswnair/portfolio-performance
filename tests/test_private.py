import math

import numpy as np
import pandas as pd
import pytest

from portfolio_performance import private as pe


def grouped(rows):
    """rows: (date, start_nav, contribution, distribution, nav)."""
    frame = pd.DataFrame(rows, columns=["quarter", "start_nav", "contribution", "distribution", "nav"])
    frame["quarter"] = pd.to_datetime(frame["quarter"])
    return frame.set_index("quarter")


def index_of(points):
    return pd.Series({pd.Timestamp(d): v for d, v in points.items()})


def test_multiples_worked_by_hand():
    m = pe.multiples(paid_in=100.0, distributed=60.0, nav=80.0)
    assert m == pytest.approx({"tvpi": 1.4, "dpi": 0.6, "rvpi": 0.8})
    assert math.isnan(pe.multiples(0.0, 0.0, 0.0)["tvpi"])


def test_ks_pme_worked_by_hand():
    # 100 in when the index is at 100, 150 out when it is at 200:
    # 150 / (100 * 200/100) = 0.75. The index doubled; the fund made 1.5x.
    g = grouped([("2020-12-31", 0, 100, 0, 100), ("2024-12-31", 0, 0, 150, 0)])
    idx = index_of({"2020-12-31": 100.0, "2024-12-31": 200.0})
    assert pe.ks_pme(g, idx) == pytest.approx(0.75)


def test_with_a_flat_index_ks_pme_is_the_multiple_and_direct_alpha_the_irr():
    g = grouped([("2022-12-31", 0, 100, 0, 100), ("2023-12-31", 0, 50, 20, 140), ("2024-12-31", 0, 0, 30, 140)])
    flat = index_of({"2022-12-31": 50.0, "2023-12-31": 50.0, "2024-12-31": 50.0})
    assert pe.ks_pme(g, flat) == pytest.approx((20 + 30 + 140) / 150)
    assert pe.direct_alpha(g, flat) == pytest.approx(pe.flows_irr(g), abs=1e-10)


def test_direct_alpha_worked_by_hand():
    # 100 in, 133.1 back two years (730 days) later; the index rose 21% over
    # the same two years. Carried forward, the 100 is 121, so direct alpha
    # = (133.1 / 121)^(1/2) - 1 = 4.88%.
    g = grouped([("2021-01-01", 0, 100, 0, 100), ("2023-01-01", 0, 0, 0, 133.1)])
    idx = index_of({"2021-01-01": 100.0, "2023-01-01": 121.0})
    assert pe.direct_alpha(g, idx) == pytest.approx(math.sqrt(133.1 / 121) - 1, abs=1e-4)


def test_long_nickels_and_pme_plus_on_a_flat_index_earn_nothing():
    # 100 in, 50 out, 60 left. In a flat index the same flows leave 50 and
    # earn 0%. PME+ scales the distribution by (100 - 60) / 50 = 0.8 so the
    # index ends at 60: flows -100, +40, +60, IRR 0%.
    g = grouped([("2021-12-31", 0, 100, 0, 100), ("2022-12-31", 0, 0, 50, 70), ("2023-12-31", 0, 0, 0, 60)])
    flat = index_of({"2021-12-31": 1.0, "2022-12-31": 1.0, "2023-12-31": 1.0})
    assert pe.long_nickels(g, flat) == pytest.approx(0.0, abs=1e-9)
    assert pe.pme_plus(g, flat) == pytest.approx(0.0, abs=1e-9)


def test_long_nickels_gives_up_when_the_index_account_runs_dry():
    g = grouped([("2021-12-31", 0, 100, 0, 100), ("2022-12-31", 0, 0, 300, 50)])
    idx = index_of({"2021-12-31": 1.0, "2022-12-31": 1.0})
    assert math.isnan(pe.long_nickels(g, idx))


def test_starting_nav_counts_as_money_paid_in():
    # A fund worth 100 when the record starts, 110 a year later: 10%.
    g = grouped([("2023-12-31", 100, 0, 0, 100), ("2024-12-31", 0, 0, 0, 110)])
    assert pe.flows_irr(g) == pytest.approx(0.10, abs=1e-3)


def test_missing_index_levels_are_an_error():
    g = grouped([("2023-12-31", 100, 0, 0, 100), ("2024-12-31", 0, 0, 0, 110)])
    with pytest.raises(ValueError, match="no level"):
        pe.ks_pme(g, index_of({"2024-12-31": 1.0}))


def panel():
    rows = [
        # quarter, fund, strategy, initial date, committed, paid in, unfunded, nav, distributed
        ("2024-03-31", "Fund A", "Buyout", "2019-05-01", 100, 80, 20, 90, 10),
        ("2024-06-30", "Fund A", "Buyout", "2019-05-01", 100, 85, 15, 92, 20),
        ("2024-09-30", "Fund A", "Buyout", "2019-05-01", 100, 85, 15, 95, 30),
        ("2024-06-30", "Fund B", "Venture", "2024-05-15", 50, 10, 40, 9, 0),
        ("2024-09-30", "Fund B", "Venture", "2024-05-15", 50, 15, 35, 15, 0),
        ("2024-03-31", "Fund C", "Buyout", "2012-01-01", 70, 70, 0, 12, 100),
    ]
    frame = pd.DataFrame(rows, columns=["quarter", "fund", "strategy", "initial_date", "committed", "paid_in", "unfunded", "nav", "distributed"])
    frame["quarter"] = pd.to_datetime(frame["quarter"])
    frame["initial_date"] = pd.to_datetime(frame["initial_date"])
    frame["irr"] = [0.10, 0.11, 0.12, -0.2, 0.0, 0.15]
    frame["multiple"] = np.nan
    return frame


def test_flows_come_from_changes_in_the_cumulative_figures():
    flows = pe.quarterly_flows(panel()).set_index(["fund", "quarter"])
    a = flows.loc["Fund A"]
    assert a.loc["2024-03-31", "start"] and a.loc["2024-03-31", "contribution"] == 0
    assert a.loc["2024-06-30", ["contribution", "distribution"]].tolist() == [5, 10]
    assert a.loc["2024-09-30", ["contribution", "distribution"]].tolist() == [0, 10]
    # A fund that first appears later brings its whole history with it.
    assert flows.loc[("Fund B", pd.Timestamp("2024-06-30")), "contribution"] == 10
    # A fund that drops out is wound up at its last NAV the next quarter.
    c = flows.loc["Fund C"]
    assert c.loc["2024-06-30", "wound_up"] and c.loc["2024-06-30", "distribution"] == 12


def test_program_returns_worked_by_hand():
    # NAV 100, 10 called in the quarter, NAV 115 at the end:
    # (115 - 100 - 10) / (100 + 0.5 * 10) = 4.762%.
    g = grouped([("2024-03-31", 100, 0, 0, 100), ("2024-06-30", 0, 10, 0, 115)])
    assert pe.program_returns(g).iloc[0] == pytest.approx(5 / 105)


def test_quartiles_and_ranks():
    values = pd.Series([0.05, 0.10, 0.15, 0.20, 0.25])
    groups = pd.Series([2015] * 5)
    breaks = pe.quartile_breaks(values, groups).loc[2015]
    assert breaks[["q1", "median", "q3"]].tolist() == pytest.approx([0.10, 0.15, 0.20])
    assert [pe.quartile_rank(v, breaks) for v in (0.21, 0.15, 0.11, 0.01)] == [1, 2, 3, 4]
    assert pe.quartile_rank(float("nan"), breaks) is None


def test_reported_j_curve_buckets_by_age():
    out = pe.reported_j_curve(panel(), step=1.0)
    assert out.loc[1.0, "irr_median"] == pytest.approx(-0.1)
    assert out["observations"].sum() == 6
