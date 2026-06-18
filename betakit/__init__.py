"""betakit — dependency-free CAPM beta/alpha estimation.

Ordinary-least-squares regression of an asset's returns on the market's returns
to estimate beta (systematic risk), alpha (Jensen's), R², and correlation.
"""
from .beta import RegressionResult, regress, capm_expected_return

__all__ = ["RegressionResult", "regress", "capm_expected_return"]
