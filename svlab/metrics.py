"""Performance and significance statistics.

Includes the Probabilistic Sharpe Ratio and the Deflated Sharpe Ratio
(Bailey and Lopez de Prado), which correct a backtest's Sharpe ratio for short
samples, fat tails, and the number of strategy variants that were tried. Trying
many variants and keeping the best is the most common way researchers fool
themselves; the deflated ratio prices that in.
"""
from __future__ import annotations

import math
from statistics import NormalDist, fmean, pstdev

_N = NormalDist()
EULER_GAMMA = 0.5772156649


def sharpe(returns: list[float], periods_per_year: int = 252) -> float:
    """Annualized Sharpe ratio of per-period returns (zero risk-free rate)."""
    if len(returns) < 2:
        return 0.0
    sd = pstdev(returns)
    return 0.0 if sd == 0 else fmean(returns) / sd * math.sqrt(periods_per_year)


def max_drawdown(returns: list[float]) -> float:
    """Largest peak-to-trough fall of the cumulative log-return curve (positive number)."""
    peak = equity = 0.0
    worst = 0.0
    for r in returns:
        equity += r
        peak = max(peak, equity)
        worst = max(worst, peak - equity)
    return worst


def _moments(returns: list[float]) -> tuple[float, float, float, float]:
    n = len(returns)
    mu = fmean(returns)
    sd = pstdev(returns)
    if sd == 0:
        return mu, 0.0, 0.0, 3.0
    skew = sum((r - mu) ** 3 for r in returns) / n / sd ** 3
    kurt = sum((r - mu) ** 4 for r in returns) / n / sd ** 4
    return mu, sd, skew, kurt


def probabilistic_sharpe(returns: list[float], benchmark_sr: float = 0.0) -> float:
    """P(true per-period Sharpe > benchmark), adjusting for sample size, skew and kurtosis."""
    n = len(returns)
    if n < 3:
        return 0.5
    mu, sd, skew, kurt = _moments(returns)
    if sd == 0:
        return 0.5
    sr = mu / sd
    denom = math.sqrt(max(1e-12, 1 - skew * sr + (kurt - 1) / 4 * sr * sr))
    return _N.cdf((sr - benchmark_sr) * math.sqrt(n - 1) / denom)


def expected_max_sharpe(trial_sharpes: list[float]) -> float:
    """Per-period Sharpe the best of N unskilled trials would reach by luck alone."""
    n = len(trial_sharpes)
    if n < 2:
        return 0.0
    sd = pstdev(trial_sharpes)
    return sd * ((1 - EULER_GAMMA) * _N.inv_cdf(1 - 1 / n)
                 + EULER_GAMMA * _N.inv_cdf(1 - 1 / (n * math.e)))


def deflated_sharpe(best_returns: list[float], trial_sharpes: list[float]) -> float:
    """PSR of the chosen strategy against the luck-adjusted benchmark from all trials tried."""
    return probabilistic_sharpe(best_returns, expected_max_sharpe(trial_sharpes))


def per_period_sharpe(returns: list[float]) -> float:
    sd = pstdev(returns) if len(returns) > 1 else 0.0
    return 0.0 if sd == 0 else fmean(returns) / sd
