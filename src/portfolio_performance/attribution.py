"""Return attribution: Brinson-Fachler, Carino linking and Karnosky-Singer.

Brinson-Fachler, one period, segments i
    R_b              = sum wb_i rb_i
    allocation_i     = (wp_i - wb_i) (rb_i - R_b)
    selection_i      = wb_i (rp_i - rb_i)
    interaction_i    = (wp_i - wb_i) (rp_i - rb_i)
    The three add up to R_p - R_b. Measuring allocation against R_b means
    overweighting a segment that beat the whole benchmark counts as good.

Carino linking
    Period effects add up to the period's arithmetic excess return, but
    excess returns do not add up over periods. Carino scales each period by
        k_t = [ln(1 + Rp_t) - ln(1 + Rb_t)] / (Rp_t - Rb_t)    (1 / (1 + Rp_t) if equal)
        K   = [ln(1 + Rp) - ln(1 + Rb)] / (Rp - Rb)             over the whole period
    and the linked effect is sum (k_t / K) * effect_t. The linked effects add
    up exactly to Rp - Rb for the whole period.

Karnosky-Singer, for a euro investor holding dollar assets
    c_l  dollar cash rate for the period, c_b  euro cash rate, e  the
    change in the euro value of a dollar, h_i  the share of segment i
    hedged with a forward bought at the start of the period.
    Exact euro return of a segment:
        R_i = (1 + r_i)(1 + e) - 1 + h_i [(1 + c_b) / (1 + c_l) - (1 + e)]
    The forward locks in the interest rate gap, which is covered interest
    parity without a cross-currency basis.
    The currency return over euro cash, f = (1 + e)(1 + c_l) / (1 + c_b) - 1,
    is what holding dollars instead of euros earned. Then
        R = c_b + sum w_i (r_i - c_l) + sum w_i (1 - h_i) f + cross terms
    and the excess over the benchmark splits into
        market allocation_i  = (wp_i - wb_i)(xb_i - X_b),  x = r - c_l, X_b = sum wb_i xb_i
        selection_i          = wb_i (rp_i - rb_i)
        interaction_i        = (wp_i - wb_i)(rp_i - rb_i)
        currency_i           = [wp_i (1 - hp_i) - wb_i (1 - hb_i)] f
        cross terms          = whatever is left of the exact excess return
    Allocation is judged on returns over local cash, so a market's cash
    rate is not mistaken for its performance.

Sources: Brinson and Fachler (1985), "Measuring Non-U.S. Equity Portfolio
Performance", Journal of Portfolio Management; Carino (1999), "Combining
Attribution Effects Over Time", Journal of Performance Measurement;
Karnosky and Singer (1994), Global Asset Management and Performance
Attribution, Research Foundation of the Institute of Chartered Financial
Analysts; Bacon, Practical Portfolio Performance Measurement and
Attribution (2008), chapters 5 to 7.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

EFFECTS = ["allocation", "selection", "interaction"]
CURRENCY_EFFECTS = ["allocation", "selection", "interaction", "currency", "cross"]


def brinson_fachler(wp: pd.Series, wb: pd.Series, rp: pd.Series, rb: pd.Series) -> pd.DataFrame:
    """One period's effects by segment."""
    for s in (wb, rp, rb):
        if not s.index.equals(wp.index):
            raise ValueError("weights and returns must have the same segments")
    Rb = float((wb * rb).sum())
    out = pd.DataFrame({
        "allocation": (wp - wb) * (rb - Rb),
        "selection": wb * (rp - rb),
        "interaction": (wp - wb) * (rp - rb),
    })
    out["total"] = out.sum(axis=1)
    return out


def carino_k(rp: float, rb: float) -> float:
    """Carino's scaling factor for one pair of returns."""
    if abs(rp - rb) < 1e-15:
        return 1.0 / (1.0 + rp)
    return (math.log1p(rp) - math.log1p(rb)) / (rp - rb)


def carino_link(effects: pd.DataFrame, rp: pd.Series, rb: pd.Series) -> pd.Series:
    """Links period effects (one row per period, one column per effect) so
    they add up to the cumulative excess return over the whole period."""
    if not effects.index.equals(rp.index) or not rp.index.equals(rb.index):
        raise ValueError("effects and returns must cover the same periods")
    total_p = float(np.prod(1 + rp) - 1)
    total_b = float(np.prod(1 + rb) - 1)
    K = carino_k(total_p, total_b)
    k = pd.Series([carino_k(a, b) for a, b in zip(rp, rb)], index=rp.index)
    return effects.mul(k / K, axis=0).sum()


def hedged_return(r: float | np.ndarray, e: float, c_local: float, c_base: float, hedge: float | np.ndarray) -> float | np.ndarray:
    """Exact euro return of a dollar asset with a share `hedge` of its
    starting value sold forward for the period."""
    return (1 + r) * (1 + e) - 1 + hedge * ((1 + c_base) / (1 + c_local) - (1 + e))


def currency_return(e: float, c_local: float, c_base: float) -> float:
    """What a dollar held in cash earned over euro cash."""
    return (1 + e) * (1 + c_local) / (1 + c_base) - 1


def karnosky_singer(wp: pd.Series, wb: pd.Series, rp: pd.Series, rb: pd.Series, hp: pd.Series, hb: pd.Series,
                    e: float, c_local: float, c_base: float) -> tuple[pd.DataFrame, float]:
    """One period's effects by segment for a euro investor in dollar
    assets, and the cross terms for the whole portfolio. Returns are local
    (dollar) returns. The effects plus the cross terms add up to the exact
    excess return in euros."""
    f = currency_return(e, c_local, c_base)
    xb = rb - c_local
    Xb = float((wb * xb).sum())
    out = pd.DataFrame({
        "allocation": (wp - wb) * (xb - Xb),
        "selection": wb * (rp - rb),
        "interaction": (wp - wb) * (rp - rb),
        "currency": (wp * (1 - hp) - wb * (1 - hb)) * f,
    })
    exact_p = float((wp * hedged_return(rp, e, c_local, c_base, hp)).sum())
    exact_b = float((wb * hedged_return(rb, e, c_local, c_base, hb)).sum())
    cross = (exact_p - exact_b) - float(out.to_numpy().sum())
    return out, cross


def currency_split(w: pd.Series, r: pd.Series, h: pd.Series, e: float, c_local: float, c_base: float) -> dict:
    """How much the euro return differs from the dollar return, split into
    the dollar's move on unhedged assets and the result of the hedges.
        unhedged  sum w_i (1 - h_i)(1 + r_i) e
        hedged    sum w_i h_i [r_i e + (1 + c_b) / (1 + c_l) - 1]
    The two add up exactly to (euro return - dollar return)."""
    unhedged = float((w * (1 - h) * (1 + r) * e).sum())
    hedged = float((w * h * (r * e + (1 + c_base) / (1 + c_local) - 1)).sum())
    return {"unhedged": unhedged, "hedged": hedged}
