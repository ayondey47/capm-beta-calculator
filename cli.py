#!/usr/bin/env python3
"""Command-line interface for betakit.

Provide a CSV with asset and market return columns (one period per row):

    python cli.py returns.csv --asset AAPL --market SPY
    python cli.py returns.csv --asset AAPL --market SPY --rf 0.0001 --mkt 0.0004

If the file has no header, the first column is the asset and the second the
market.
"""
import argparse
import csv

from betakit import regress, capm_expected_return


def _read(path, asset_col, market_col):
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    if not rows:
        raise ValueError("empty file")

    def is_num(s):
        try:
            float(s); return True
        except ValueError:
            return False

    has_header = any(not is_num(c) for c in rows[0])
    if has_header and asset_col and market_col:
        ai, mi = rows[0].index(asset_col), rows[0].index(market_col)
        data = rows[1:]
    else:
        ai, mi = 0, 1
        data = rows[1:] if has_header else rows

    asset, market = [], []
    for r in data:
        if len(r) > max(ai, mi) and r[ai].strip() and r[mi].strip():
            asset.append(float(r[ai]))
            market.append(float(r[mi]))
    return asset, market


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="CAPM beta/alpha calculator.")
    parser.add_argument("csv", help="CSV of asset & market returns")
    parser.add_argument("--asset", help="asset column name")
    parser.add_argument("--market", help="market column name")
    parser.add_argument("--rf", type=float, default=None, help="per-period risk-free rate")
    parser.add_argument("--mkt", type=float, default=None, help="expected market return")
    args = parser.parse_args(argv)

    asset, market = _read(args.csv, args.asset, args.market)
    res = regress(asset, market)
    print(f"Observations:  {res.n}")
    print(f"Beta:          {res.beta:+.4f}")
    print(f"Alpha:         {res.alpha:+.6f} per period")
    print(f"Correlation:   {res.correlation:+.4f}")
    print(f"R-squared:     {res.r_squared:.4f}")
    if args.rf is not None and args.mkt is not None:
        er = capm_expected_return(res.beta, args.rf, args.mkt)
        print(f"CAPM expected return: {er:.6f} per period")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
