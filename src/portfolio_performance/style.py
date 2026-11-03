"""Returns-based style analysis.

Finds the mix of style indices whose returns track a fund's returns most
closely, using nothing but the fund's return history:

    minimize   Var(r - S w)
    subject to w >= 0 and sum w = 1

where r is the fund's return each month and S holds the style indices'
returns. The weights read as the fund's effective asset mix; the share of
the fund's variance they explain,

    R^2 = 1 - Var(r - S w) / Var(r),

shows how much of the fund is style and how much is the manager's own
selection. Run over rolling windows, it shows whether the style drifts.

Source: Sharpe, W. F. (1992), "Asset Allocation: Management Style and
Performance Measurement", Journal of Portfolio Management 18(2).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def style_weights(r: pd.Series, styles: pd.DataFrame) -> tuple[pd.Series, float]:
    """The style weights and R^2 for one window of returns."""
    frame = pd.concat([r.rename("_fund"), styles], axis=1, join="inner").dropna()
    if len(frame) < styles.shape[1] + 2:
        raise ValueError("style analysis needs more months than style indices")
    y = frame["_fund"].to_numpy()
    X = frame.drop(columns="_fund").to_numpy()
    n = X.shape[1]
    cov = np.cov(np.column_stack([X, y]), rowvar=False, ddof=1)
    sxx, sxy, syy = cov[:n, :n], cov[:n, n], cov[n, n]

    def tracking_variance(w):
        return w @ sxx @ w - 2 * w @ sxy + syy

    def gradient(w):
        return 2 * sxx @ w - 2 * sxy

    start = np.full(n, 1.0 / n)
    result = minimize(
        tracking_variance, start, jac=gradient, method="SLSQP", bounds=[(0.0, 1.0)] * n,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones(n)}],
        options={"ftol": 1e-14, "maxiter": 500},
    )
    if not result.success:
        raise RuntimeError(f"style analysis did not converge: {result.message}")
    w = np.clip(result.x, 0.0, None)
    w = w / w.sum()
    r2 = 1.0 - tracking_variance(w) / syy if syy > 0 else float("nan")
    return pd.Series(w, index=styles.columns), float(r2)


def rolling_style(r: pd.Series, styles: pd.DataFrame, window: int = 36) -> pd.DataFrame:
    """Style weights and R^2 over each rolling window, indexed by the window's last month."""
    frame = pd.concat([r.rename("_fund"), styles], axis=1, join="inner").dropna()
    rows = {}
    for end in range(window, len(frame) + 1):
        part = frame.iloc[end - window:end]
        weights, r2 = style_weights(part["_fund"], part.drop(columns="_fund"))
        rows[part.index[-1]] = {**weights.to_dict(), "r2": r2}
    return pd.DataFrame.from_dict(rows, orient="index")
