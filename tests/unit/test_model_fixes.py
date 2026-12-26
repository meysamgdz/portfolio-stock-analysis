"""Regression tests for the risk model: tail sampling, constraints and loss probability."""
import re

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from modules.FatTailStock import FatTailStock
from modules.ModernPortfolioTheory import ModernPortfolioTheory


def make_prices(mean_vol: dict, n: int = 500, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n)
    return pd.DataFrame(
        {t: 100 * np.cumprod(1 + rng.normal(m, v, n)) for t, (m, v) in mean_vol.items()},
        index=dates,
    )


@pytest.fixture
def risk_return_prices():
    """SAFE has low risk and low return, RISKY has high risk and high return."""
    return make_prices({"SAFE": (0.0001, 0.004), "RISKY": (0.01, 0.02)})


def set_tails(mpt, alpha, x_min):
    for ticker in mpt.tickers:
        mpt.alpha[ticker] = [(alpha, x_min), (alpha, x_min)]


def test_x_min_keeps_full_precision():
    fts = FatTailStock(make_prices({"LOWVOL": (0.0, 0.001)}))
    fts.get_fat_tail_metrics()
    fit = fts.fit_powerlaw().loc["left", "LOWVOL"].power_law
    alpha, x_min = fts.alpha.loc["left", "LOWVOL"]
    assert x_min == pytest.approx(fit.xmin, rel=1e-9)
    assert alpha == pytest.approx(fit.alpha, rel=1e-9)


@pytest.mark.parametrize("sign", [-1, 1], ids=["losses", "gains"])
def test_sampled_tails_have_the_fitted_exponent(risk_return_prices, sign):
    np.random.seed(0)
    mpt = ModernPortfolioTheory(risk_return_prices[["RISKY"]])
    mpt.n_days = 400_000
    set_tails(mpt, alpha=3.0, x_min=0.01)
    moves = sign * mpt.sample_mixed_returns()
    # Hill estimator far in the tail: density exponent alpha means survival exponent alpha - 1
    survival_exponent = 1 / np.mean(np.log(moves[moves >= 0.05] / 0.05))
    assert survival_exponent == pytest.approx(2.0, rel=0.15)


def test_simulated_mean_matches_the_historical_mean(risk_return_prices):
    np.random.seed(0)
    mpt = ModernPortfolioTheory(risk_return_prices)
    mpt.n_days = 1_000_000
    simulated = mpt.sample_mixed_returns().mean(axis=1)
    assert simulated == pytest.approx(mpt.lin_returns.mean().values, abs=1.5e-4)


def test_tail_probability_uses_each_assets_own_threshold(risk_return_prices):
    mpt = ModernPortfolioTheory(risk_return_prices)
    results, w, idx = mpt.powerlaw_assets(n_portfolios=20, n_paths=2)
    alpha, x_min = np.array(mpt.alpha.loc["left"].tolist()).T
    mu_eff = alpha.min() - 1
    returns = mpt.lin_returns
    tail_prob = norm.cdf(-x_min, returns.mean(), returns.std())
    amplitudes = (w * x_min) ** mu_eff * tail_prob
    half = w ** (mu_eff / 2)
    expected = np.log(amplitudes.sum() + half @ mpt.compute_tail_covariance(mu_eff) @ half)
    assert results[0, idx] == pytest.approx(expected)


def test_sampled_loss_never_exceeds_full_price(risk_return_prices):
    np.random.seed(0)
    mpt = ModernPortfolioTheory(risk_return_prices[["RISKY"]])
    mpt.n_days = 50_000
    set_tails(mpt, alpha=1.5, x_min=0.01)
    assert mpt.sample_mixed_returns().min() >= -1


@pytest.mark.parametrize("asset_type, risk_row", [("normal", 0), ("powerlaw", 2)])
def test_min_return_constrains_the_optimum(risk_return_prices, asset_type, risk_row):
    np.random.seed(0)
    mpt = ModernPortfolioTheory(risk_return_prices, asset_type)
    mpt.compute_mpt_params(n_portfolios=200, n_paths=50)
    lo, hi = mpt._results[1].min(), mpt._results[1].max()
    target = lo + 0.8 * (hi - lo)
    assert mpt._results[1, mpt._lowest_risk_indx] < target  # the constraint is binding

    mpt.compute_mpt_params(n_portfolios=200, n_paths=50, min_return=target)
    idx = mpt._lowest_risk_indx
    feasible = mpt._results[1] >= target
    assert feasible[idx]
    assert mpt._results[risk_row, idx] == mpt._results[risk_row, feasible].min()


def test_unreachable_min_return_is_reported(risk_return_prices):
    mpt = ModernPortfolioTheory(risk_return_prices, "normal")
    with pytest.raises(ValueError, match="minimum return"):
        mpt.compute_mpt_params(n_portfolios=50, n_paths=5, min_return=1000.0)


def printed_log_probability(text):
    return float(re.search(r"Logarithm of loss probability.*: (\S+)", text).group(1))


def test_normal_loss_probability_is_the_lower_tail(risk_return_prices, capsys):
    mpt = ModernPortfolioTheory(risk_return_prices, "normal", big_loss=0.1)
    mpt.compute_mpt_params(n_portfolios=50, n_paths=5)
    mpt.plot_frontier()
    vol, ret = mpt._results[:2, mpt._lowest_risk_indx]
    expected = np.log(norm.cdf((-0.1 - ret) / vol))
    assert printed_log_probability(capsys.readouterr().out) == pytest.approx(expected, abs=0.006)


def test_powerlaw_loss_probability_depends_on_loss_size(risk_return_prices, capsys):
    mpt = ModernPortfolioTheory(risk_return_prices, "powerlaw", big_loss=0.1)
    mpt.compute_mpt_params(n_portfolios=50, n_paths=5)
    mpt.plot_frontier()
    expected = mpt._results[2, mpt._lowest_risk_indx]
    assert printed_log_probability(capsys.readouterr().out) == pytest.approx(expected, abs=0.006)


def test_test_return_ignores_column_order(risk_return_prices):
    mpt = ModernPortfolioTheory(risk_return_prices, "normal")
    mpt.w_opt = np.array([0.9, 0.1])
    reordered = risk_return_prices[["RISKY", "SAFE"]]
    assert mpt.compute_test_return(reordered) == pytest.approx(
        mpt.compute_test_return(risk_return_prices))
