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


def test_a_fully_hedged_dollar_cash_holding_earns_the_rate_gap():
    # Zero local return, dollar up 2%, dollar rate 1%, euro rate 0.5% for the
    # period: the hedge leaves exactly 1.005 / 1.01 - 1.
    assert at.hedged_return(0.0, 0.02, 0.01, 0.005, 1.0) == pytest.approx(1.005 / 1.01 - 1)
    # Unhedged: (1.03)(1.02) - 1.
    assert at.hedged_return(0.03, 0.02, 0.01, 0.005, 0.0) == pytest.approx(1.03 * 1.02 - 1)


def test_karnosky_singer_adds_up_to_the_exact_excess_return():
    wp, wb = segments(0.65, 0.35), segments(0.60, 0.40)
    rp, rb = segments(0.04, 0.01), segments(0.03, 0.012)
    hp, hb = segments(0.0, 1.0), segments(0.0, 1.0)
    e, cl, cb = -0.015, 0.012, 0.005
    effects, cross = at.karnosky_singer(wp, wb, rp, rb, hp, hb, e, cl, cb)
    exact = float((wp * at.hedged_return(rp, e, cl, cb, hp)).sum() - (wb * at.hedged_return(rb, e, cl, cb, hb)).sum())
    assert effects.to_numpy().sum() + cross == pytest.approx(exact)
    # The currency effect comes only from holding more unhedged equity:
    # (0.65 - 0.60) * f, f = (1 - 1.5%)(1 + 1.2%) / (1 + 0.5%) - 1.
    f = (1 + e) * (1 + cl) / (1 + cb) - 1
    assert effects["currency"].sum() == pytest.approx(0.05 * f)
    assert abs(cross) < 1e-3


def test_same_weights_and_hedges_leave_only_selection():
    w, h = segments(0.6, 0.4), segments(0.0, 1.0)
    effects, _ = at.karnosky_singer(w, w, segments(0.05, 0.02), segments(0.03, 0.02), h, h, 0.01, 0.01, 0.0)
    assert effects["allocation"].sum() == pytest.approx(0.0)
    assert effects["currency"].sum() == pytest.approx(0.0)
    assert effects["selection"].sum() == pytest.approx(0.6 * 0.02)


def test_currency_split_adds_up():
    w, r, h = segments(0.6, 0.4), segments(0.05, 0.01), segments(0.0, 1.0)
    e, cl, cb = 0.02, 0.012, 0.004
    split = at.currency_split(w, r, h, e, cl, cb)
    euro = float((w * at.hedged_return(r, e, cl, cb, h)).sum())
    dollar = float((w * r).sum())
    assert split["unhedged"] + split["hedged"] == pytest.approx(euro - dollar)
