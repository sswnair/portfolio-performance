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


def test_no_commitments_leave_only_public_assets():
    fund = pacing.Fund(assets=1000.0, target=0.15, public_return=0.06, years=3)
    out = pacing.simulate(fund, 0.0, pacing.Params())
    assert out["public"].tolist() == pytest.approx([1060.0, 1123.6, 1191.016])
    assert (out["pe_nav"] == 0).all()


def test_the_solved_commitment_settles_at_the_target():
    fund = pacing.Fund(assets=10_000.0, target=0.15, years=20)
    p = pacing.Params()
    share = pacing.solve_share(fund, p)
    path = pacing.simulate(fund, share, p)
    assert path.loc[20, "pe_share"] == pytest.approx(0.15, abs=1e-8)
    assert path["pe_share"].max() < 0.155
    assert pacing.first_year_at(path, 0.15) <= 12


def test_a_fall_in_public_markets_raises_the_private_share():
    # With private equity NAV unchanged and public assets down 30%, the share
    # moves from n / (n + P) to n / (n + 0.7 P).
    fund = pacing.Fund(assets=10_000.0, target=0.15, years=10)
    p = pacing.Params()
    base = pacing.simulate(fund, 0.04, p)
    hit = pacing.simulate(fund, 0.04, p, shock_year=6, shock=0.30)
    n, public = base.loc[6, "pe_nav"], base.loc[6, "public"]
    assert hit.loc[6, "pe_share"] == pytest.approx(n / (n + 0.7 * public))
    assert hit.loc[6, "pe_share"] > base.loc[6, "pe_share"]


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


def test_pausing_after_a_crash_brings_the_share_back_sooner():
    fund = pacing.Fund(assets=10_000.0, target=0.15, years=20)
    p = pacing.Params()
    share = pacing.solve_share(fund, p)
    keep = pacing.simulate(fund, share, p, shock_year=10, shock=0.30, pe_shock=0.10)
    pause = pacing.simulate(fund, share, p, shock_year=10, shock=0.30, pe_shock=0.10, pause_years=2)
    assert keep.loc[10, "pe_share"] == pytest.approx(pause.loc[10, "pe_share"])
    assert pause.loc[11, "commitment"] == 0 and pause.loc[13, "commitment"] > 0
    assert pacing.first_year_at(pause, 0.15, after=10, from_above=True) <= pacing.first_year_at(keep, 0.15, after=10, from_above=True)
