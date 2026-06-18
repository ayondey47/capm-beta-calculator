"""CAPM beta via ordinary least squares.

Regresses asset returns (y) on market returns (x):  y = alpha + beta * x.
Beta is the slope (systematic risk vs the market), alpha the intercept
(Jensen's alpha, the average excess return not explained by the market), and R²
the fraction of the asset's variance explained by the market.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class RegressionResult:
    beta: float          # slope
    alpha: float         # intercept (per-period)
    r_squared: float     # goodness of fit, 0..1
    correlation: float   # Pearson correlation of asset & market returns
    n: int               # number of observations


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs)


def regress(asset_returns: Sequence[float], market_returns: Sequence[float]) -> RegressionResult:
    """OLS regression of *asset_returns* on *market_returns*.

    Both sequences must be the same length (paired per period) with at least two
    points and non-zero market variance.
    """
    if len(asset_returns) != len(market_returns):
        raise ValueError("asset and market return series must be the same length")
    n = len(asset_returns)
    if n < 2:
        raise ValueError("need at least two paired observations")

    mx = _mean(market_returns)
    my = _mean(asset_returns)

    cov = sum((x - mx) * (y - my) for x, y in zip(market_returns, asset_returns))
    var_x = sum((x - mx) ** 2 for x in market_returns)
    var_y = sum((y - my) ** 2 for y in asset_returns)

    # Treat near-zero variance as zero: an exact == 0 check is unreliable because
    # e.g. [0.05, 0.05, 0.05] yields a ~1e-34 residual from float rounding.
    ss_x = sum(x * x for x in market_returns)
    if var_x <= 1e-12 * max(ss_x, 1e-300):
        raise ValueError("market returns have zero variance; beta is undefined")

    beta = cov / var_x
    alpha = my - beta * mx

    if var_y == 0:
        # Asset is constant: market explains none of its (zero) variance.
        r_squared = 0.0
        correlation = 0.0
    else:
        correlation = cov / math.sqrt(var_x * var_y)
        r_squared = correlation ** 2

    return RegressionResult(beta=beta, alpha=alpha, r_squared=r_squared,
                            correlation=correlation, n=n)


def capm_expected_return(beta: float, risk_free: float, market_return: float) -> float:
    """CAPM expected return: r_f + beta * (r_market - r_f)."""
    return risk_free + beta * (market_return - risk_free)
