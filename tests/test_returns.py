import math

import pandas as pd
import pytest

from portfolio_performance import returns as rt


def days(*dates):
    return pd.to_datetime(list(dates))


def test_daily_twr_ignores_a_flow_at_the_end_of_the_day():
    # Day 1: 100 -> 105, +5%. Day 2: 50 comes in at the end of the day and
    # the value is 160, so the portfolio earned (160 - 50) / 105 - 1 = 4.7619%.
    # Linked: 1.05 * 110/105 - 1 = 10%, the same as 100 growing to 110 with no flow.
    values = pd.Series([105.0, 160.0], index=days("2025-01-02", "2025-01-03"))
    flows = pd.Series([0.0, 50.0], index=values.index)
    r = rt.daily_twr(values, flows, start_value=100.0)
    assert r.iloc[0] == pytest.approx(0.05)
    assert r.iloc[1] == pytest.approx(110 / 105 - 1)
    assert rt.link(r) == pytest.approx(0.10)


def test_daily_twr_with_flows_at_the_start_of_the_day():
    # 50 arrives before the day starts: 160 / (105 + 50) - 1 = 3.2258%.
    values = pd.Series([105.0, 160.0], index=days("2025-01-02", "2025-01-03"))
    flows = pd.Series([0.0, 50.0], index=values.index)
    r = rt.daily_twr(values, flows, start_value=100.0, timing="start")
    assert r.iloc[1] == pytest.approx(160 / 155 - 1)


def test_daily_twr_refuses_an_empty_start():
    values = pd.Series([0.0, 10.0], index=days("2025-01-02", "2025-01-03"))
    with pytest.raises(ValueError):
        rt.daily_twr(values)


def test_modified_dietz_worked_by_hand():
    # 100 to 160 over 30 days with 50 in on day 10: weight 20/30.
    # (160 - 100 - 50) / (100 + 50 * 20/30) = 10 / 133.33 = 7.5%.
    r = rt.modified_dietz(100.0, 160.0, [("2025-01-11", 50.0)], "2025-01-01", "2025-01-31")
    assert r == pytest.approx(10 / (100 + 50 * 20 / 30))
    with pytest.raises(ValueError):
        rt.modified_dietz(100.0, 160.0, [("2025-03-01", 50.0)], "2025-01-01", "2025-01-31")


def test_linking_and_annualizing():
    assert rt.link([0.10, -0.10]) == pytest.approx(-0.01)
    # 21% over two years is 10% a year.
    assert rt.annualize(0.21, "2023-01-01", "2025-01-01") == pytest.approx(0.10, abs=2e-4)
    assert rt.annualize_periods(0.21, 24, 12) == pytest.approx(0.10)
    with pytest.raises(ValueError, match="GIPS"):
        rt.annualize(0.05, "2025-01-01", "2025-06-30")
    with pytest.raises(ValueError, match="GIPS"):
        rt.annualize_periods(0.05, 6, 12)


def test_irr_worked_by_hand():
    # Pay 100, get 110 back 365 days later: 10%.
    assert rt.irr(days("2024-01-01", "2024-12-31"), [-100.0, 110.0]) == pytest.approx(0.10, abs=1e-12)
    # Pay 100, get 10 after a year and 110 after two: 10% exactly.
    assert rt.irr(days("2023-01-01", "2024-01-01", "2024-12-31"), [-100.0, 10.0, 110.0]) == pytest.approx(0.10, abs=2e-4)
    with pytest.raises(ValueError):
        rt.irr(days("2024-01-01", "2024-12-31"), [100.0, 110.0])


def test_gross_and_net_of_fees():
    net = pd.Series([0.01, 0.02], index=days("2025-01-31", "2025-02-28"))
    fees = pd.Series([1.0, 2.0], index=net.index)
    start = pd.Series([1000.0, 1000.0], index=net.index)
    assert list(rt.gross_from_net(net, fees, start)) == pytest.approx([0.011, 0.022])
    # 1% a year taken monthly from a 2% gross month: 1.02 * 0.99^(1/12) - 1.
    assert rt.net_from_gross(0.02, 0.01, 12) == pytest.approx(1.02 * 0.99 ** (1 / 12) - 1)


def test_composite_and_dispersion_worked_by_hand():
    # Weights 300 and 100: composite 0.75 * 10% + 0.25 * 5% = 8.75%.
    # Asset-weighted dispersion sqrt(0.75 * 1.25%^2 + 0.25 * 3.75%^2) = 2.165%.
    assert rt.composite_return([0.10, 0.05], [300, 100]) == pytest.approx(0.0875)
    assert rt.dispersion([0.10, 0.05], [300, 100]) == pytest.approx(math.sqrt(0.75 * 0.0125**2 + 0.25 * 0.0375**2))
    assert rt.dispersion([0.10, 0.05]) == pytest.approx(math.sqrt(2 * 0.025**2))
    assert math.isnan(rt.dispersion([0.10]))
    with pytest.raises(ValueError):
        rt.composite_return([], [])


def test_period_returns_use_the_last_value_in_each_period():
    index = pd.Series([100.0, 101.0, 110.0, 99.0], index=days("2025-01-15", "2025-01-31", "2025-02-27", "2025-03-31"))
    r = rt.period_returns(index)
    assert list(r) == pytest.approx([110 / 101 - 1, 99 / 110 - 1])


def unit_priced_fund():
    """A worked example: a fund that deals at its NAV per share.

    Day 0: 1,000 units at 10.00, worth 10,000.
    Day 1: NAV per share 10.20 (+2%). An investor buys 200 units for 2,040.
           Units 1,200, value 12,240.
    Day 2: NAV per share 9.996 (-2%). An investor sells 300 units for 2,998.80.
           Units 900, value 8,996.40.
    """
    dates = days("2025-01-02", "2025-01-03")
    values = pd.Series([12_240.0, 8_996.40], index=dates)
    flows = pd.Series([2_040.0, -2_998.80], index=dates)
    return values, flows


def test_time_weighted_return_equals_the_change_in_nav_per_share():
    # Day 1: (12,240 - 2,040) / 10,000 - 1 = +2%. Day 2: (8,996.40 + 2,998.80) / 12,240 - 1 = -2%.
    # Linked: 1.02 * 0.98 - 1 = -0.04%, the same as 9.996 / 10.00 - 1.
    values, flows = unit_priced_fund()
    r = rt.daily_twr(values, flows, start_value=10_000.0)
    assert list(r) == pytest.approx([0.02, -0.02])
    assert rt.link(r) == pytest.approx(9.996 / 10.0 - 1)


def test_modified_dietz_misses_when_big_flows_meet_big_moves():
    # One valuation at the end instead of one per flow:
    # (8,996.40 - 10,000 - (2,040 - 2,998.80)) / (10,000 + 2,040 * 1/2) = -0.41%,
    # ten times the true -0.04%.
    values, flows = unit_priced_fund()
    md = rt.modified_dietz(10_000.0, 8_996.40, [("2025-01-03", 2_040.0), ("2025-01-04", -2_998.80)], "2025-01-02", "2025-01-04")
    assert md == pytest.approx((8_996.40 - 10_000 - (2_040 - 2_998.80)) / (10_000 + 2_040 * 0.5))
    assert abs(md - (9.996 / 10.0 - 1)) > 0.003
