import pandas as pd
import pytest

from portfolio_performance import pacing


def test_one_commitment_worked_by_hand():
    # Year 1: 25% of 100 is called; nothing to distribute; NAV 25.
    # Year 2: 50% of the 75 left = 37.5; NAV grows to 25 * 1.13 = 28.25;
    # (2/12)^2.5 = 0.011340 of that is paid out = 0.32036; NAV = 65.4296.
    out = pacing.project_commitment(100.0, pacing.Params(), years=3)
    assert out.loc[1, ["contribution", "distribution", "nav"]].tolist() == pytest.approx([25.0, 0.0, 25.0])
    rd = (2 / 12) ** 2.5
    assert out.loc[2, "contribution"] == pytest.approx(37.5)
    assert out.loc[2, "distribution"] == pytest.approx(rd * 28.25)
    assert out.loc[2, "nav"] == pytest.approx(28.25 + 37.5 - rd * 28.25)
    assert out.loc[3, "unfunded"] == pytest.approx(100 - 25 - 37.5 - 18.75)


def test_everything_held_is_paid_out_at_the_end_of_the_fund_life():
    # In year 12 the distribution rate reaches 1, so the NAV left is only the
    # small amount called that year (50% of what was still unfunded).
    p = pacing.Params()
    assert pacing.distribution_rate(12, p) == 1.0
    assert pacing.distribution_rate(15, p) == 1.0
    out = pacing.project_commitment(100.0, p, years=12)
    assert out.loc[12, "nav"] == pytest.approx(out.loc[12, "contribution"])
    assert out.loc[12, "contribution"] == pytest.approx(0.5 * out.loc[11, "unfunded"])


def test_a_yield_floor_on_distributions():
    p = pacing.Params(yield_rate=0.05)
    assert pacing.distribution_rate(1, p) == 0.05


def test_programs_add_up_their_vintages():
    p = pacing.Params()
    one = pacing.project_commitment(100.0, p, 5)
    program = pacing.project_program({1: 100.0, 2: 100.0}, p, 5)
    assert program.loc[2, "contribution"] == pytest.approx(one.loc[2, "contribution"] + one.loc[1, "contribution"])


def test_fit_recovers_the_parameters_that_made_the_data():
    truth = pacing.Params(contribution_rates=(0.30, 0.45), growth=0.10, life=14.0, bow=3.0)
    observed = pacing.model_profile(truth, 18)
    fitted = pacing.fit(observed)
    assert fitted.contribution_rates == pytest.approx((0.30, 0.45), abs=1e-3)
    assert fitted.growth == pytest.approx(0.10, abs=1e-3)
    assert fitted.bow == pytest.approx(3.0, abs=1e-2)
    assert fitted.life == pytest.approx(14.0, abs=1e-2)


def test_profile_counts_a_fund_in_its_year_of_life():
    import pandas as pd

    rows = []
    for k in range(12):
        rows.append({"quarter": pd.Timestamp("2024-06-30"), "initial_date": pd.Timestamp("2022-03-31"), "committed": 100.0,
                     "paid_in": 60.0 + k, "distributed": 6.0, "nav": 66.0})
    out = pacing.profile(pd.DataFrame(rows))
    # 2.25 years old: year 3. Median paid in 65.5 of 100.
    assert list(out.index) == [3]
    assert out.loc[3, "called"] == pytest.approx(0.655)


def test_june_2021_private_equity_comes_from_the_change_the_report_states(sample):
    # FY2022 annual report: private equity $41,858,719,812 at June 30, 2022,
    # "approximately $346.8 million higher than the previous fiscal year";
    # the CTF $149,373,956,149 at June 30, 2021.
    june = pacing.june_values(sample.annual)
    assert june.loc["2021-06-30", "private_equity"] == pytest.approx(41_858_719_812 - 346.8e6)
    assert june.loc["2021-06-30", "weight"] == pytest.approx((41_858_719_812 - 346.8e6) / 149_373_956_149)
    assert june.loc["2023-06-30", "weight"] == pytest.approx(45_925_855_959 / 157_734_509_415)


def test_the_2022_drift_is_the_weight_arithmetic(sample):
    # w (1 + r_pe) / (1 + r_fund) with private equity at 19.9% and the fund at 5.4%.
    fy = pacing.fiscal_years(sample.annual)
    start = (41_858_719_812 - 346.8e6) / 149_373_956_149
    assert fy.loc[2022, "drift_weight"] == pytest.approx(start * 1.199 / 1.054)
    assert fy.loc[2022, "moved_out_of_public_equity"] == pytest.approx(3_627.9e6)
    assert fy.loc[2023, "pe_return"] == pytest.approx(-0.028)


def test_a_year_of_calls_and_distributions_worked_by_hand():
    # Paper parameters: 25% called in year 1, 50% of what is left after;
    # growth 13%, life 12, bow 2.5. Fund A is 2.5 years old (year 3) with 40
    # unfunded and a NAV of 100: calls 0.5 * 40 = 20, distributions
    # (3/12)^2.5 * 100 * 1.13 = 3.53. Fund B has no investment date yet: year 1,
    # calls 0.25 * 80 = 20, nothing to distribute.
    funds = pd.DataFrame({"quarter": pd.Timestamp("2026-06-30"), "initial_date": [pd.Timestamp("2023-12-31"), pd.NaT],
                          "unfunded": [40.0, 80.0], "nav": [100.0, 0.0]})
    out = pacing.forecast_year(funds, pacing.Params())
    assert out["calls"].tolist() == pytest.approx([20.0, 20.0])
    assert out["distributions"].tolist() == pytest.approx([(3 / 12) ** 2.5 * 113.0, 0.0])


def test_the_model_tested_on_a_year_already_reported(review):
    mc = review.model_check
    assert mc["end"] == pd.Timestamp("2026-06-30") and mc["matched"] == mc["funds"]
    assert mc["expected_calls"] / mc["actual_calls"] == pytest.approx(1, abs=0.25)
    assert mc["expected_distributions"] / mc["actual_distributions"] == pytest.approx(1, abs=0.25)
