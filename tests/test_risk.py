import math

import numpy as np
import pandas as pd
import pytest

from portfolio_performance import risk


def monthly(values):
    return pd.Series(values, index=pd.date_range("2024-01-31", periods=len(values), freq="ME"), dtype=float)


def test_tracking_error_and_information_ratio_worked_by_hand():
    # Active returns +1%, -1%, +1%, -1%: mean 0, so IR 0; sample sd = 0.011547,
    # times sqrt(12) = 4.0%.
    r = monthly([0.02, 0.00, 0.03, 0.01])
    b = monthly([0.01, 0.01, 0.02, 0.02])
    assert risk.tracking_error(r, b) == pytest.approx(np.std([0.01, -0.01, 0.01, -0.01], ddof=1) * math.sqrt(12))
    assert risk.information_ratio(r, b) == pytest.approx(0.0, abs=1e-12)


def test_sharpe_and_sortino_worked_by_hand():
    # Excess returns 2%, -1%, 2%, -1%: mean 0.5%, sample sd 1.732%.
    # Sharpe = 0.005 * 12 / (0.017321 * sqrt(12)) = 1.0.
    # Downside deviation = sqrt((0 + 1 + 0 + 1) / 4) * 1% = 0.7071%;
    # Sortino = 0.06 / (0.007071 * sqrt(12)) = 2.449.
    r = monthly([0.03, 0.00, 0.03, 0.00])
    rf = monthly([0.01, 0.01, 0.01, 0.01])
    assert risk.sharpe(r, rf) == pytest.approx(0.06 / (np.std([0.02, -0.01, 0.02, -0.01], ddof=1) * math.sqrt(12)))
    assert risk.sharpe(r, rf) == pytest.approx(1.0)
    assert risk.sortino(r, rf) == pytest.approx(0.06 / (math.sqrt(0.5) * 0.01 * math.sqrt(12)))


def test_beta_of_a_fund_that_moves_twice_as_much():
    b = monthly([0.01, -0.02, 0.03, 0.00])
    assert risk.beta(2 * b, b) == pytest.approx(2.0)


def test_max_drawdown_worked_by_hand():
    # Growth 1.10, 0.88, 0.924: the fall from 1.10 to 0.88 is 20%.
    assert risk.max_drawdown(monthly([0.10, -0.20, 0.05])) == pytest.approx(-0.20)
    assert risk.max_drawdown(monthly([0.01, 0.02])) == 0.0


def test_capture_ratios_worked_by_hand():
    # Up months (b > 0): fund 2% and 4%, benchmark 1% and 3%.
    # Up capture = (1.02 * 1.04)^0.5 - 1 over (1.01 * 1.03)^0.5 - 1.
    r = monthly([0.02, -0.01, 0.04, -0.03])
    b = monthly([0.01, -0.02, 0.03, -0.02])
    up = (math.sqrt(1.02 * 1.04) - 1) / (math.sqrt(1.01 * 1.03) - 1)
    down = (math.sqrt(0.99 * 0.97) - 1) / (math.sqrt(0.98 * 0.98) - 1)
    assert risk.capture(r, b, up=True) == pytest.approx(up)
    assert risk.capture(r, b, up=False) == pytest.approx(down)


def test_annual_return():
    assert risk.annual_return(monthly([0.01] * 12)) == pytest.approx(1.01**12 - 1)
    assert math.isnan(risk.annual_return(monthly([])))


def test_alpha_of_a_fund_that_beats_by_a_constant():
    b = monthly(np.linspace(-0.03, 0.04, 24))
    rf = monthly([0.001] * 24)
    r = b + 0.002
    alpha, t = risk.alpha_t(r + monthly(np.tile([1e-4, -1e-4], 12)), b, rf)
    assert alpha == pytest.approx(0.024, abs=1e-3)
    assert t > 10


def test_rolling_active_return():
    r = monthly([0.02] * 36)
    b = monthly([0.01] * 36)
    active = risk.rolling_active(r, b, months=12)
    assert len(active) == 25
    assert active.iloc[0] == pytest.approx(1.02**12 - 1.01**12)


def test_series_with_nothing_in_common():
    a = monthly([0.01, 0.02])
    b = pd.Series([0.01], index=pd.to_datetime(["2030-01-31"]))
    with pytest.raises(ValueError):
        risk.tracking_error(a, b)
