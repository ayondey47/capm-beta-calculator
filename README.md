# CAPM Beta Calculator

[![tests](https://github.com/ayondey47/capm-beta-calculator/actions/workflows/tests.yml/badge.svg)](https://github.com/ayondey47/capm-beta-calculator/actions/workflows/tests.yml)

A dependency-free tool that estimates a stock's **CAPM beta** by ordinary
least-squares regression of its returns on the market's returns. It also reports
**alpha** (Jensen's), the **correlation**, **R²**, and the CAPM expected return —
no NumPy/statsmodels required.

## Install

Python 3.10+ standard library only.

```bash
git clone https://github.com/ayondey47/capm-beta-calculator.git
cd capm-beta-calculator
```

## Usage

CSV with an asset return column and a market return column, one period per row:

```bash
python cli.py returns.csv --asset AAPL --market SPY
```

```
Observations:  252
Beta:          +1.2143
Alpha:         +0.000180 per period
Correlation:   +0.8421
R-squared:     0.7091
```

Add `--rf` (per-period risk-free rate) and `--mkt` (expected market return) to
also print the CAPM expected return `r_f + β·(r_m − r_f)`.

## Library use

```python
from betakit import regress, capm_expected_return

res = regress(asset_returns, market_returns)
res.beta, res.alpha, res.r_squared, res.correlation

capm_expected_return(beta=1.5, risk_free=0.02, market_return=0.08)  # 0.11
```

`beta` is the regression slope (systematic risk vs the market — `1.0` moves with
the market, `>1` is more volatile, `<0` moves opposite). `alpha` is the
per-period intercept. `regress` raises `ValueError` on mismatched lengths, fewer
than two points, or zero market variance.

## Tests

```bash
python -m pytest
```

12 tests verify beta = 1 when the asset equals the market, beta = 2 / −1 for
doubled / inverted series, alpha recovery, a hand-computed OLS example
(β = 0.7), R² bounds, the constant-asset and zero-market-variance edge cases
(including the float-rounding-robust variance check), and the CAPM formula.

## License

MIT — see [LICENSE](LICENSE).
