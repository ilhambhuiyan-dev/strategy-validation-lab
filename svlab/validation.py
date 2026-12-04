"""The validation pipeline: four independent ways to catch a strategy that only looks good.

1. Walk-forward: choose parameters on one window, score them on the next, roll on.
   Only the out-of-sample pieces count.
2. Sealed holdout: the final slice of data is not touched until the very end, and
   only the single configuration chosen beforehand is run on it, once.
3. Permutation test: shuffle the order of the market's returns many times. Real
   structure (trend, mean reversion) is destroyed by shuffling while the return
   distribution is kept. If the strategy does about as well on shuffled markets,
   its result is likely luck.
4. Cost stress: rerun with harsher trading costs. An edge that vanishes with a
   small cost increase is not tradable.
Plus the Deflated Sharpe Ratio over every variant that was tried.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Callable, Sequence

from .backtest import Strategy, run
from .metrics import deflated_sharpe, max_drawdown, per_period_sharpe, sharpe

StrategyFactory = Callable[..., Strategy]


@dataclass
class WalkForwardResult:
    oos_returns: list[float]
    chosen: list[tuple]                 # parameters picked in each in-sample window
    windows: list[tuple[int, int, int]]  # (train_start, test_start, test_end)
    trial_sharpes: list[float] = field(default_factory=list)


def walk_forward(prices: Sequence[float], factory: StrategyFactory, grid: list[tuple],
                 train: int, test: int, cost_bps: float = 1.0) -> WalkForwardResult:
    if train <= 0 or test <= 0:
        raise ValueError("train and test must be positive")
    oos: list[float] = []
    chosen, windows, trials = [], [], []
    start = 0
    while start + train + test <= len(prices):
        train_px = prices[start: start + train]
        scored = []
        for params in grid:
            rets = run(train_px, factory(*params), cost_bps).returns
            scored.append((sharpe(rets), params))
            trials.append(per_period_sharpe(rets))
        best = max(scored)[1]
        # The test window starts one bar early so the first position has its full history boundary.
        test_px = prices[start + train - 1: start + train + test]
        oos += run(test_px, factory(*best), cost_bps).returns
        chosen.append(best)
        windows.append((start, start + train, start + train + test))
        start += test
    return WalkForwardResult(oos, chosen, windows, trials)


def permutation_pvalue(prices: Sequence[float], strategy: Strategy, rng: random.Random,
                       n_perm: int = 200, cost_bps: float = 1.0) -> float:
    """Share of shuffled markets where the strategy did at least as well (with a +1 correction)."""
    real = sharpe(run(prices, strategy, cost_bps).returns)
    log_rets = [math.log(b / a) for a, b in zip(prices, prices[1:])]
    beat = 0
    for _ in range(n_perm):
        shuffled = log_rets[:]
        rng.shuffle(shuffled)
        px = [prices[0]]
        for r in shuffled:
            px.append(px[-1] * math.exp(r))
        if sharpe(run(px, strategy, cost_bps).returns) >= real:
            beat += 1
    return (beat + 1) / (n_perm + 1)


def cost_stress(prices: Sequence[float], strategy: Strategy, costs_bps: list[float]) -> dict[float, float]:
    return {c: round(sharpe(run(prices, strategy, c).returns), 3) for c in costs_bps}


@dataclass
class Report:
    walk_forward_sharpe: float
    walk_forward_max_dd: float
    deflated_sharpe: float
    holdout_sharpe: float
    permutation_p: float
    cost_stress: dict[float, float]
    final_params: tuple
    verdict: str


def validate(prices: Sequence[float], factory: StrategyFactory, grid: list[tuple], *,
             holdout_frac: float = 0.2, train: int = 500, test: int = 125,
             cost_bps: float = 1.0, rng: random.Random | None = None,
             n_perm: int = 200) -> Report:
    rng = rng or random.Random(0)
    cut = int(len(prices) * (1 - holdout_frac))
    research, holdout = prices[:cut], prices[cut - 1:]   # holdout is sealed until the end

    wf = walk_forward(research, factory, grid, train, test, cost_bps)
    final = wf.chosen[-1]                                   # decided before touching the holdout
    strategy = factory(*final)
    # Deflate for every configuration that was tried on the research data.
    trial_srs = [per_period_sharpe(run(research, factory(*g), cost_bps).returns) for g in grid]
    dsr = deflated_sharpe(wf.oos_returns, trial_srs)
    perm_p = permutation_pvalue(research, strategy, rng, n_perm, cost_bps)
    stress = cost_stress(research, strategy, [cost_bps, cost_bps * 2, cost_bps * 4])
    hold = sharpe(run(holdout, strategy, cost_bps).returns)   # run exactly once

    wf_sr = sharpe(wf.oos_returns)
    passed = wf_sr > 0 and dsr > 0.95 and perm_p < 0.05 and hold > 0 and stress[cost_bps * 2] > 0
    return Report(round(wf_sr, 3), round(max_drawdown(wf.oos_returns), 4), round(dsr, 3),
                  round(hold, 3), round(perm_p, 4), stress, final,
                  "PASS" if passed else "FAIL")
