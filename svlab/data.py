"""Synthetic price series for testing the harness without any real strategy or market data."""
from __future__ import annotations

import math
import random


def random_walk(n: int, rng: random.Random, start: float = 100.0,
                drift: float = 0.0, vol: float = 0.01) -> list[float]:
    """Geometric random walk: log returns are i.i.d. normal. No strategy should beat it after costs."""
    prices = [start]
    for _ in range(n - 1):
        prices.append(prices[-1] * math.exp(rng.gauss(drift, vol)))
    return prices


def trending_walk(n: int, rng: random.Random, start: float = 100.0, vol: float = 0.01,
                  persistence: float = 0.3) -> list[float]:
    """Random walk with autocorrelated returns, so a trend-following rule has a real (synthetic) edge."""
    prices, prev = [start], 0.0
    for _ in range(n - 1):
        r = persistence * prev + rng.gauss(0.0, vol)
        prices.append(prices[-1] * math.exp(r))
        prev = r
    return prices


def log_returns(prices: list[float]) -> list[float]:
    return [math.log(b / a) for a, b in zip(prices, prices[1:])]
