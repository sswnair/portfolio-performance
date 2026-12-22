"""Return attribution: Brinson-Fachler and Carino linking.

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

Sources: Brinson and Fachler (1985), "Measuring Non-U.S. Equity Portfolio
Performance", Journal of Portfolio Management; Carino (1999), "Combining
Attribution Effects Over Time", Journal of Performance Measurement; Bacon,
Practical Portfolio Performance Measurement and Attribution (2008),
chapters 5 and 6.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

EFFECTS = ["allocation", "selection", "interaction"]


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
