"""Run: python3 examples/demo.py

Validates the same simple rule on two synthetic markets: one with a planted
trend effect, one pure random walk. The pipeline should pass the first and
reject the second, even though both can look profitable in a naive backtest.
"""
import pathlib
import random
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from svlab import momentum, run, sharpe, validate  # noqa: E402
from svlab.data import random_walk, trending_walk  # noqa: E402

GRID = [(k,) for k in (1, 2, 3, 5, 10)]

for name, prices in [("planted trend", trending_walk(2500, random.Random(1))),
                     ("random walk", random_walk(2500, random.Random(2)))]:
    best_naive = max(sharpe(run(prices, momentum(*g)).returns) for g in GRID)
    r = validate(prices, momentum, GRID, rng=random.Random(3), n_perm=100)
    print(f"\n== {name} ==")
    print(f"  best naive in-sample Sharpe : {best_naive:6.2f}   (what a careless backtest would report)")
    print(f"  walk-forward Sharpe         : {r.walk_forward_sharpe:6.2f}")
    print(f"  deflated Sharpe (prob.)     : {r.deflated_sharpe:6.3f}")
    print(f"  permutation p-value         : {r.permutation_p:6.4f}")
    print(f"  sealed holdout Sharpe       : {r.holdout_sharpe:6.2f}")
    print(f"  cost stress (bps: Sharpe)   : {r.cost_stress}")
    print(f"  VERDICT                     : {r.verdict}")
