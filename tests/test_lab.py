import math
import random
import unittest
from statistics import fmean, pstdev

from svlab import (run, momentum, moving_average_crossover, sharpe, max_drawdown,
                   probabilistic_sharpe, deflated_sharpe, expected_max_sharpe,
                   walk_forward, permutation_pvalue, cost_stress, validate)
from svlab.data import random_walk, trending_walk

GRID = [(k,) for k in (1, 2, 3, 5, 10)]


class BacktestTests(unittest.TestCase):
    def test_no_lookahead(self):
        seen = []

        def peek(history):
            seen.append(len(history))
            with self.assertRaises(IndexError):
                history[len(history)]          # the next bar must be invisible
            return 1
        run([100, 101, 102, 103], peek)
        self.assertEqual(seen, [1, 2, 3])

    def test_position_earns_next_bar_and_pays_costs(self):
        prices = [100.0, 110.0, 99.0]
        res = run(prices, lambda h: 1, cost_bps=10)
        self.assertAlmostEqual(res.returns[0], math.log(1.1) - 0.001)
        self.assertAlmostEqual(res.returns[1], math.log(0.9))   # no new trade, no cost
        self.assertEqual(res.trades, 1)

    def test_rejects_bad_signals_and_params(self):
        with self.assertRaises(ValueError):
            run([1, 2, 3], lambda h: 2)
        with self.assertRaises(ValueError):
            moving_average_crossover(10, 5)


class MetricTests(unittest.TestCase):
    def test_sharpe_and_drawdown(self):
        r = [0.01, -0.005, 0.02, -0.01]
        self.assertAlmostEqual(sharpe(r, 1), fmean(r) / pstdev(r))
        self.assertAlmostEqual(max_drawdown([0.1, -0.05, -0.1, 0.2]), 0.15)

    def test_psr_rises_with_more_evidence(self):
        rng = random.Random(1)
        short = [rng.gauss(0.001, 0.01) for _ in range(50)]
        long = [rng.gauss(0.001, 0.01) for _ in range(5000)]
        self.assertGreater(probabilistic_sharpe(long), probabilistic_sharpe(short))

    def test_more_trials_raise_the_luck_bar(self):
        rng = random.Random(2)
        few = [rng.gauss(0, 0.05) for _ in range(5)]
        many = [rng.gauss(0, 0.05) for _ in range(500)]
        self.assertGreater(expected_max_sharpe(many), expected_max_sharpe(few))
        returns = [rng.gauss(0.0005, 0.01) for _ in range(1000)]
        self.assertLess(deflated_sharpe(returns, many), deflated_sharpe(returns, few))


class ValidationTests(unittest.TestCase):
    def test_walk_forward_windows_never_overlap_their_tests(self):
        px = random_walk(1200, random.Random(3))
        wf = walk_forward(px, momentum, GRID, train=400, test=200)
        tests = [(a, b) for (_, a, b) in wf.windows]
        for (a1, b1), (a2, b2) in zip(tests, tests[1:]):
            self.assertLessEqual(b1, a2)
        for train_start, test_start, _ in wf.windows:
            self.assertEqual(test_start - train_start, 400)

    def test_permutation_flags_real_structure_but_not_noise(self):
        rng = random.Random(4)
        trend = trending_walk(1500, random.Random(5))
        noise = random_walk(1500, random.Random(6))
        self.assertLess(permutation_pvalue(trend, momentum(1), rng, n_perm=60), 0.05)
        self.assertGreater(permutation_pvalue(noise, momentum(1), rng, n_perm=60), 0.05)

    def test_cost_stress_is_monotonic(self):
        px = trending_walk(1000, random.Random(7))
        stress = cost_stress(px, momentum(1), [1, 5, 20])
        self.assertGreater(stress[1], stress[5])
        self.assertGreater(stress[5], stress[20])

    def test_full_pipeline_passes_planted_edge_and_rejects_random_walks(self):
        for seed in (1, 2):
            good = validate(trending_walk(2500, random.Random(seed)), momentum, GRID,
                            rng=random.Random(seed), n_perm=60)
            bad = validate(random_walk(2500, random.Random(seed)), momentum, GRID,
                           rng=random.Random(seed), n_perm=60)
            self.assertEqual(good.verdict, "PASS")
            self.assertEqual(bad.verdict, "FAIL")


if __name__ == "__main__":
    unittest.main()
