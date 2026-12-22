"""The review of the sample, against the numbers the README gives."""

import pandas as pd
import pytest


def test_the_sample_covers_what_the_readme_says(sample, review):
    assert review.ctf.quarters[0] == pd.Timestamp("2024-03-31") and review.as_of == pd.Timestamp("2026-09-30")
    assert sample.panel["quarter"].nunique() == 14
    assert review.estimate.as_of == pd.Timestamp("2026-12-21")
    assert sorted(set(pd.to_datetime(sample.monthly["month"]).dt.year)) == [2023, 2025, 2026]


def test_how_current_each_source_is(review):
    src = review.sources
    assert src["quarterly"] == (pd.Timestamp("2024-03-31"), pd.Timestamp("2026-09-30"))
    assert src["monthly"] == (pd.Timestamp("2026-11-30"), [2023, 2025, 2026])
    assert src["policy"] == pd.Timestamp("2025-12-18")
    assert src["private_equity"] == (pd.Timestamp("2023-03-31"), pd.Timestamp("2026-06-30"))
    assert src["oregon"] == pd.Timestamp("2026-06-30") and src["prices"] == pd.Timestamp("2026-12-21")


def test_returns_against_the_benchmarks(review):
    t = review.ctf.trailing
    assert t.loc[("Total Fund", "fund"), "1y"] == pytest.approx(0.0830)
    assert t.loc[("Total Fund", "passive"), "1y"] == pytest.approx(0.1104)
    assert t.loc[("Total Fund", "iva"), "1y"] == pytest.approx(0.1326)
    assert t.loc[("Total Fund", "fund"), "10y"] == pytest.approx(0.0992)
    assert t.loc[("Total Fund", "tucs_public"), "3y"] == pytest.approx(0.1255)


def test_ten_quarters_of_attribution(review):
    w = review.windows["all"]
    tot = w["total"]
    assert len(w["quarters"]) == 10
    assert tot["fund"] == pytest.approx(0.243, abs=5e-4) and tot["passive"] == pytest.approx(0.355, abs=5e-4)
    assert round(tot["policy"] * 100, 1) == 0.3 and round(tot["allocation"] * 100, 1) == 0.9
    assert round(tot["selection"] * 100, 1) == -12.4 and round(tot["overlay"] * 100, 1) == -0.3
    assert round(w["classes"].loc["Private Equity", "selection"] * 100, 1) == -12.1


def test_managers(review):
    h = review.managers.history.set_index(["section", "manager"])["excess_a_year"]
    assert round(h[("Global", "Arrowstreet Capital")] * 100, 1) == 7.5
    assert round(h[("Global", "BLS Capital")] * 100, 1) == -17.0
    assert round(h[("Non-U.S.", "GQG Partners")] * 100, 1) == -12.5


def test_private_equity(review):
    hz = review.program.horizons.loc["Whole period"]
    assert hz["irr"] == pytest.approx(0.094, abs=5e-4)
    assert hz["long_nickels"] == pytest.approx(0.203, abs=5e-4)
    assert hz["ks_pme"] == pytest.approx(0.80, abs=5e-3)
    assert hz["direct_alpha"] == pytest.approx(-0.090, abs=5e-4)


def test_private_equity_weight_and_the_2022_fall(review):
    w = review.weights
    assert w["weight"].iloc[-1] == pytest.approx(0.276, abs=5e-4) and w["target"].iloc[-1] == pytest.approx(0.27)
    fy = review.fiscal_years.loc[2022]
    assert round(fy["start_weight"] * 100, 1) == 27.8 and round(fy["drift_weight"] * 100, 1) == 31.6
    assert round(fy["end_weight"] * 100, 1) == 28.0


def test_the_answer_on_private_equity_follows_the_policy(review):
    from portfolio_performance.report import answers, target_pct

    assert target_pct(0.245) == "24.5%" and target_pct(0.27) == "27%"
    text = answers(review)[4][1]
    # Policy 2.10.050 of December 18, 2025: 27% for 2026, 26%, 24.5%, then
    # 23% for 2029. The April 2022 policy's path ended at 25% for 2025, and
    # its 26% target for 2022 put the top of the range at 31%.
    assert "December 2025 policy sets 27% for 2026 and steps it down to 23% by 2029" in text
    assert "the policy before it was heading for 25% by 2025" in text
    assert "31.6%, above the 31% top of its range" in text
    assert round(review.fiscal_years.loc[2023, "end_weight"] * 100, 1) == 29.1


def test_the_model_and_its_test(review):
    mc, ya = review.model_check, review.year_ahead
    assert round(mc["expected_calls"] / 1e9, 1) == 6.0 and round(mc["actual_calls"] / 1e9, 1) == 5.3
    assert round(mc["expected_distributions"] / 1e9, 1) == 9.5 and round(mc["actual_distributions"] / 1e9, 1) == 8.4
    assert round(ya["calls"] / 1e9, 1) == 5.9 and round(ya["distributions"] / 1e9, 1) == 10.2


def test_the_estimate_and_its_checks(review):
    est = review.estimate
    assert round(est.value / 1e9, 1) == 194.3 and round(est.change * 100, 1) == -1.0
    bt = review.backtest
    assert (bt["error"] < 0).all() and round(-bt["error"].mean() * 100, 2) == 0.93
    assert round(bt["private_left_out"].mean() * 100, 2) == 0.98
    mc = review.monthly_check
    assert len(mc) == 21
    assert round(mc["difference"].mean() * 100, 2) == -0.40 and round(mc["difference"].abs().max() * 100, 2) == 1.72
