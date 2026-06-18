import pytest

from betakit import regress, capm_expected_return


def test_beta_one_when_asset_equals_market():
    market = [0.01, -0.02, 0.03, -0.01, 0.005]
    res = regress(market, market)
    assert res.beta == pytest.approx(1.0)
    assert res.alpha == pytest.approx(0.0, abs=1e-12)
    assert res.r_squared == pytest.approx(1.0)
    assert res.correlation == pytest.approx(1.0)


def test_beta_two_when_asset_doubles_market():
    market = [0.01, -0.02, 0.03, -0.01, 0.005]
    asset = [2 * m for m in market]
    res = regress(asset, market)
    assert res.beta == pytest.approx(2.0)
    assert res.r_squared == pytest.approx(1.0)


def test_alpha_captured():
    # asset = 0.5*market + 0.002 constant alpha.
    market = [0.01, -0.02, 0.03, -0.01, 0.005, 0.02]
    asset = [0.5 * m + 0.002 for m in market]
    res = regress(asset, market)
    assert res.beta == pytest.approx(0.5)
    assert res.alpha == pytest.approx(0.002)


def test_negative_beta():
    market = [0.01, -0.02, 0.03, -0.01]
    asset = [-1 * m for m in market]  # moves opposite the market
    res = regress(asset, market)
    assert res.beta == pytest.approx(-1.0)
    assert res.correlation == pytest.approx(-1.0)


def test_r_squared_between_zero_and_one():
    market = [0.01, -0.02, 0.03, -0.01, 0.005, 0.015, -0.025]
    asset = [0.8 * m + 0.01 * (i % 2) for i, m in enumerate(market)]  # noisy
    res = regress(asset, market)
    assert 0.0 <= res.r_squared <= 1.0


def test_known_ols_values():
    # Hand-computable: market=[1,2,3,4], asset=[2,4,5,4] (use as returns).
    market = [1, 2, 3, 4]
    asset = [2, 4, 5, 4]
    res = regress(asset, market)
    # slope = cov/var: mx=2.5,my=3.75; cov= sum((x-mx)(y-my))
    # (-1.5)(-1.75)+(-.5)(.25)+(.5)(1.25)+(1.5)(.25)=2.625-0.125+0.625+0.375=3.5
    # var_x = 2.25+0.25+0.25+2.25 = 5 -> beta=0.7
    assert res.beta == pytest.approx(0.7)
    assert res.alpha == pytest.approx(3.75 - 0.7 * 2.5)


def test_length_mismatch():
    with pytest.raises(ValueError):
        regress([0.01, 0.02], [0.01])


def test_too_few_points():
    with pytest.raises(ValueError):
        regress([0.01], [0.02])


def test_zero_market_variance():
    with pytest.raises(ValueError):
        regress([0.01, 0.02, 0.03], [0.05, 0.05, 0.05])


def test_constant_asset_zero_r_squared():
    res = regress([0.02, 0.02, 0.02], [0.01, -0.01, 0.03])
    assert res.beta == pytest.approx(0.0)
    assert res.r_squared == 0.0


def test_capm_expected_return():
    # rf=2%, market=8%, beta=1.5 => 2% + 1.5*(6%) = 11%.
    assert capm_expected_return(1.5, 0.02, 0.08) == pytest.approx(0.11)


def test_capm_beta_zero_returns_risk_free():
    assert capm_expected_return(0.0, 0.03, 0.09) == pytest.approx(0.03)
