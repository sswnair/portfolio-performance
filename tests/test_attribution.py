import numpy as np
import pandas as pd
import pytest

from portfolio_performance import attribution as at


def segments(a, b):
    return pd.Series([a, b], index=["equity", "bonds"], dtype=float)


def test_brinson_fachler_worked_by_hand():
    # Portfolio 60/40 earning 10% and 4%; benchmark 50/50 earning 8% and 5%.
    # Rb = 6.5%, Rp = 7.6%.
    # Allocation: 0.1 * (8% - 6.5%) + (-0.1) * (5% - 6.5%) = 0.15% + 0.15% = 0.30%
    # Selection:  0.5 * 2% + 0.5 * (-1%) = 0.50%
    # Interaction: 0.1 * 2% + (-0.1) * (-1%) = 0.30%
    out = at.brinson_fachler(segments(0.6, 0.4), segments(0.5, 0.5), segments(0.10, 0.04), segments(0.08, 0.05))
    assert out["allocation"].sum() == pytest.approx(0.003)
    assert out["selection"].sum() == pytest.approx(0.005)
    assert out["interaction"].sum() == pytest.approx(0.003)
    assert out["total"].sum() == pytest.approx(0.076 - 0.065)


def test_segments_must_match():
    with pytest.raises(ValueError):
        at.brinson_fachler(segments(0.6, 0.4), pd.Series([1.0], index=["equity"]), segments(0.1, 0.1), segments(0.1, 0.1))


def test_carino_linked_effects_add_up_to_the_cumulative_excess():
    rp = pd.Series([0.05, -0.02, 0.03])
    rb = pd.Series([0.04, -0.01, 0.025])
    effects = pd.DataFrame({"allocation": [0.004, -0.003, 0.002], "selection": rp - rb - pd.Series([0.004, -0.003, 0.002])})
    linked = at.carino_link(effects, rp, rb)
    assert linked.sum() == pytest.approx(np.prod(1 + rp) - np.prod(1 + rb))


def test_carino_factor_when_the_returns_are_equal():
    assert at.carino_k(0.05, 0.05) == pytest.approx(1 / 1.05)
    assert at.carino_k(0.05, 0.04) == pytest.approx((np.log(1.05) - np.log(1.04)) / 0.01)
