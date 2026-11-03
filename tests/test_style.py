import numpy as np
import pandas as pd
import pytest

from portfolio_performance.style import rolling_style, style_weights


def styles(months=60, seed=7):
    rng = np.random.default_rng(seed)
    index = pd.date_range("2015-01-31", periods=months, freq="ME")
    return pd.DataFrame(rng.normal(0.006, 0.04, size=(months, 3)), index=index, columns=["growth", "value", "bonds"])


def test_a_fund_that_is_exactly_a_mix_of_styles():
    s = styles()
    fund = 0.7 * s["growth"] + 0.3 * s["value"]
    w, r2 = style_weights(fund, s)
    assert w["growth"] == pytest.approx(0.7, abs=1e-6)
    assert w["value"] == pytest.approx(0.3, abs=1e-6)
    assert w["bonds"] == pytest.approx(0.0, abs=1e-6)
    assert r2 == pytest.approx(1.0, abs=1e-9)


def test_a_constant_extra_return_does_not_change_the_weights():
    # Sharpe's method minimizes the variance of the tracking difference, so
    # a steady 0.2% a month of selection leaves the weights alone.
    s = styles()
    fund = 0.5 * s["growth"] + 0.5 * s["bonds"] + 0.002
    w, r2 = style_weights(fund, s)
    assert w["growth"] == pytest.approx(0.5, abs=1e-6)
    assert r2 == pytest.approx(1.0, abs=1e-9)


def test_weights_stay_long_only_and_add_to_one():
    s = styles()
    rng = np.random.default_rng(1)
    fund = 1.3 * s["growth"] - 0.3 * s["value"] + rng.normal(0, 0.01, len(s))
    w, r2 = style_weights(fund, s)
    assert (w >= -1e-12).all() and w.sum() == pytest.approx(1.0)
    assert 0 < r2 < 1


def test_too_few_months():
    s = styles(months=4)
    with pytest.raises(ValueError):
        style_weights(s["growth"], s)


def test_rolling_windows():
    s = styles(months=40)
    out = rolling_style(0.6 * s["growth"] + 0.4 * s["bonds"], s, window=36)
    assert len(out) == 5
    assert out["growth"].to_numpy() == pytest.approx(0.6, abs=1e-6)
