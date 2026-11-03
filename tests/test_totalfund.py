import numpy as np
import pandas as pd
import pytest

from portfolio_performance import totalfund as tfm
from portfolio_performance.returns import annualize


@pytest.fixture
def fund(market):
    monthly, fx, tbill, deposit = market
    return tfm.build(tfm.quarterly_inputs(monthly, fx, tbill, deposit))


def test_quarterly_inputs_compound_the_months(market):
    monthly, fx, tbill, deposit = market
    q = tfm.quarterly_inputs(monthly, fx, tbill, deposit)
    first = q.index[0]
    months = monthly.loc[first - pd.offsets.QuarterEnd(1) + pd.Timedelta(days=1):first, "AGTHX"]
    assert len(months) == 3
    assert q.loc[first, "AGTHX"] == pytest.approx(np.prod(1 + months) - 1)
    # The euro value of a dollar moves inversely to dollars per euro.
    s = fx.resample("QE").last()
    assert q.loc[first, "fx_change"] == pytest.approx(s.shift(1).loc[first] / s.loc[first] - 1)
    # Cash rates are the ones in force when the quarter starts.
    assert q.loc[first, "usd_rate"] == pytest.approx(tbill.resample("QE").last().shift(1).loc[first])


def test_effects_add_up_to_the_excess_return_every_quarter(fund):
    total = fund.effects.sum(axis=1)
    assert np.allclose(total, fund.fund - fund.benchmark, atol=1e-12)


def test_linked_effects_add_up_over_the_whole_period(fund):
    linked = tfm.linked_effects(fund)
    assert linked.sum() == pytest.approx(np.prod(1 + fund.fund) - np.prod(1 + fund.benchmark))


def test_each_years_effects_add_up_to_that_year(fund):
    years = tfm.by_year(fund)
    assert np.allclose(years[tfm.EFFECTS].sum(axis=1), years["excess"], atol=1e-12)


def test_currency_results_add_up_to_euro_less_dollar_returns(fund):
    linked = tfm.linked_currency(fund)
    assert linked.sum() == pytest.approx(np.prod(1 + fund.fund) - np.prod(1 + fund.fund_local))


def test_policy_weights_at_the_start_and_after_every_rebalance(fund):
    first = fund.weights.iloc[0]
    assert first.to_numpy() == pytest.approx(tfm.SLEEVES["policy"].to_numpy())
    for quarter in fund.rebalanced:
        nxt = fund.quarters[fund.quarters.get_loc(quarter) + 1] if quarter != fund.quarters[-1] else None
        if nxt is not None:
            assert fund.weights.loc[nxt].to_numpy() == pytest.approx(tfm.SLEEVES["policy"].to_numpy())


def test_weights_never_drift_more_than_the_band_at_a_quarter_start(fund):
    drift = (fund.weights - tfm.SLEEVES["policy"]).abs().max(axis=1)
    assert (drift <= 0.05 + 1e-12).all()


def test_same_managers_as_the_index_and_no_drift_leave_no_excess(market):
    monthly, fx, tbill, deposit = market
    copied = monthly.copy()
    for _, row in tfm.SLEEVES.iterrows():
        copied[row["manager"]] = copied[row["benchmark"]]
    inputs = tfm.quarterly_inputs(copied, fx, tbill, deposit)
    fund = tfm.build(inputs, tfm.Settings(band=0.0))
    assert np.allclose(fund.fund, fund.benchmark, atol=1e-12)


def test_money_weighted_equals_time_weighted_without_flows(market):
    monthly, fx, tbill, deposit = market
    fund = tfm.build(tfm.quarterly_inputs(monthly, fx, tbill, deposit), tfm.Settings(contribution=0.0, benefits=0.0))
    start = fund.quarters[0] - pd.offsets.QuarterEnd(1)
    twr = annualize(float(np.prod(1 + fund.fund) - 1), start, fund.quarters[-1])
    assert tfm.money_weighted(fund) == pytest.approx(twr, abs=2e-4)


def test_windows(fund):
    assert len(tfm.window(fund, 1)) == 4
    assert len(tfm.window(fund, 50)) == 0
    assert len(tfm.window(fund)) == len(fund.quarters)


def test_returns_before_fees_add_back_the_expense_ratio(market):
    # Each sleeve's dollar return rises by its expense ratio * days / 365.
    # In euros that extra return moves with the dollar, hedged or not (the
    # forward covers the starting value only), so it is multiplied by (1 + e).
    monthly, fx, tbill, deposit = market
    inputs = tfm.quarterly_inputs(monthly, fx, tbill, deposit)
    net = tfm.build(inputs)
    fees = {"AGTHX": 0.006, "AEPGX": 0.008, "PTTRX": 0.005}
    gross = tfm.build(inputs, expense_ratios=fees)
    assert np.allclose(net.fund, net.fund_gross)
    assert np.allclose(gross.fund, net.fund)
    q = gross.quarters[1]
    days = (q - gross.quarters[0]).days
    w = gross.weights.loc[q]
    e = inputs.loc[q, "fx_change"]
    extra = (w["US equity"] * 0.006 + w["International equity"] * 0.008 + w["US bonds"] * 0.005) * days / 365 * (1 + e)
    assert gross.fund_gross.loc[q] - gross.fund.loc[q] == pytest.approx(extra)


def test_per_year_scales_effects_to_the_excess_a_year():
    # Two years at 10% and 5% against 4% and 6%: cumulative 15.5% against
    # 10.24%, an excess of 5.26 points. A year: 1.155 ** 0.5 = 1.074709 and
    # 1.1024 ** 0.5 = 1.049952, an excess of 2.4757 points. Effects of 4 and
    # 1.26 points are scaled by 2.4757 / 5.26 and still add up.
    fund = pd.Series([0.10, 0.05])
    bench = pd.Series([0.04, 0.06])
    linked = pd.Series({"allocation": 0.04, "selection": 0.0126})
    out = tfm.per_year(linked, fund, bench, 2.0)
    annual = 1.155 ** 0.5 - 1.1024 ** 0.5
    assert out.sum() == pytest.approx(annual)
    assert out["allocation"] == pytest.approx(0.04 * annual / 0.0526)


def test_dollar_moves_are_kept_for_each_quarter(fund, market):
    monthly, fx, tbill, deposit = market
    inputs = tfm.quarterly_inputs(monthly, fx, tbill, deposit)
    assert np.allclose(fund.dollar, inputs.loc[fund.quarters, "fx_change"])


def test_attribution_windows_add_up_to_the_performance_table(fund):
    from portfolio_performance.pipeline import attribution_windows, currency_windows, performance_table

    perf = performance_table(fund)
    att = attribution_windows(fund)
    for window in att.columns:
        assert att.loc["total", window] == pytest.approx(perf.loc["Excess", window], abs=1e-10)
        assert att.loc[tfm.EFFECTS, window].sum() == pytest.approx(att.loc["total", window])
    # The quarter's effects are the quarter's own.
    assert np.allclose(att.loc[tfm.EFFECTS, "quarter"], fund.effects.iloc[-1])
    cur = currency_windows(fund)
    eur, usd = fund.fund.iloc[-4:], fund.fund_local.iloc[-4:]
    assert cur.loc["total", "1y"] == pytest.approx(np.prod(1 + eur) - np.prod(1 + usd))
