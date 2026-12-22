import numpy as np
import pandas as pd
import pytest

from portfolio_performance import nowcast


def test_the_overlay_moves_cash_to_fixed_income(review, sample):
    # September 30, 2026: fixed income 15.3% without the overlay and 18.0% with
    # it, cash 2.8% and 0.1%, on a fund of $196,249,902,697.
    exp = nowcast.exposures(review.ctf, "2026-09-30", sample.allocation)
    shift = (0.180 - 0.153) * 196_249_902_697
    assert exp["Fixed Income"] == pytest.approx(30_073_377_947 + shift)
    assert exp["Cash"] == pytest.approx(5_420_584_662 - shift)
    assert exp.sum() == pytest.approx(196_249_902_697, abs=10)


def test_the_estimate_moves_only_the_public_classes(review, sample):
    est = review.estimate
    days = sample.daily.loc[(sample.daily.index > est.base) & (sample.daily.index <= est.as_of)]
    growth = (1 + days).prod()
    exp = nowcast.exposures(review.ctf, est.base, sample.allocation)
    expected = sum(exp[c] * (growth[t] if (t := nowcast.PROXY.get(c)) else 1.0) for c in exp.index)
    assert est.value == pytest.approx(expected)
    assert est.by_class.loc["Private Equity", "change"] == 0.0
    assert est.path.iloc[-1] == pytest.approx(est.value)


def test_quarters_split_into_public_and_private_parts(review):
    bt = review.backtest
    # Reported return = public classes and overlay + private classes + what
    # quarterly figures cannot explain, which is a few hundredths of a point.
    rest = bt["reported"] - bt["public_reported"] - bt["private_left_out"]
    assert rest.abs().max() < 0.0006
    assert (bt["estimate"] == bt["public_estimate"]).all()


def test_months_wsib_cannot_vouch_for_are_left_out(review):
    months = set(review.monthly_check.index)
    assert pd.Timestamp("2025-12-31") not in months and pd.Timestamp("2026-01-31") not in months
    assert pd.Timestamp("2026-11-30") in months
    assert len(review.flagged_months) == 2


def test_growth_worked_by_hand():
    daily = pd.DataFrame({"ACWI": [0.01, -0.02, 0.03]}, index=pd.to_datetime(["2026-10-01", "2026-10-02", "2026-10-05"]))
    # After September 30 up to October 2: 1.01 * 0.98.
    assert nowcast.growth(daily, "2026-09-30", "2026-10-02")["ACWI"] == pytest.approx(1.01 * 0.98)


def test_summary_of_errors():
    s = nowcast.summary(pd.Series([-0.01, 0.02, -0.03]))
    assert s["mean"] == pytest.approx(-0.02 / 3) and s["worst"] == pytest.approx(-0.03) and s["count"] == 3
    assert np.isnan(nowcast.summary(pd.Series([], dtype=float))["mean"])
