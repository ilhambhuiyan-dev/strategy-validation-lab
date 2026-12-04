"""Minimal, look-ahead-safe backtester.

A strategy is a function that sees prices up to and including bar t and returns
a target position (-1, 0 or 1) to hold over the NEXT bar. The backtester enforces
that boundary: the position decided at t earns the return from t to t+1. Costs
are charged in basis points on every change of position.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from collections.abc import Sequence
from typing import Callable

Strategy = Callable[[Sequence[float]], int]


class _History(Sequence):
    """Read-only view of prices[0..t] that never exposes future bars, without copying the list."""

    def __init__(self, prices: Sequence[float], end: int):
        self._p, self._end = prices, end

    def __len__(self) -> int:
        return self._end

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self._p[j] for j in range(*i.indices(self._end))]
        if i < 0:
            i += self._end
        if not 0 <= i < self._end:
            raise IndexError("no access to future bars")
        return self._p[i]


@dataclass(frozen=True)
class Result:
    returns: list[float]      # per-bar strategy log returns, net of costs
    positions: list[int]
    trades: int


def run(prices: Sequence[float], strategy: Strategy, cost_bps: float = 1.0) -> Result:
    positions: list[int] = []
    rets: list[float] = []
    trades, pos = 0, 0
    for t in range(len(prices) - 1):
        target = strategy(_History(prices, t + 1))   # only data up to t is visible
        if target not in (-1, 0, 1):
            raise ValueError("strategy must return -1, 0 or 1")
        cost = abs(target - pos) * cost_bps / 10_000
        trades += target != pos
        pos = target
        r = math.log(prices[t + 1] / prices[t])
        rets.append(pos * r - cost)
        positions.append(pos)
    return Result(rets, positions, trades)


def moving_average_crossover(fast: int, slow: int) -> Strategy:
    """Textbook example rule (public knowledge), used only to exercise the harness."""
    if not 0 < fast < slow:
        raise ValueError("need 0 < fast < slow")

    def strategy(history: Sequence[float]) -> int:
        if len(history) < slow:
            return 0
        f = sum(history[-fast:]) / fast
        s = sum(history[-slow:]) / slow
        return 1 if f > s else -1
    return strategy


def momentum(lookback: int) -> Strategy:
    """Textbook time-series momentum: hold the sign of the last `lookback` bars' move."""
    if lookback < 1:
        raise ValueError("lookback must be >= 1")

    def strategy(history: Sequence[float]) -> int:
        if len(history) <= lookback:
            return 0
        move = history[-1] - history[-1 - lookback]
        return 1 if move > 0 else -1 if move < 0 else 0
    return strategy
