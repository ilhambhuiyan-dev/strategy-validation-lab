"""svlab: validate trading strategy ideas without fooling yourself."""
from .backtest import run, moving_average_crossover, momentum
from .metrics import sharpe, max_drawdown, probabilistic_sharpe, deflated_sharpe, expected_max_sharpe
from .validation import walk_forward, permutation_pvalue, cost_stress, validate

__all__ = ["run", "moving_average_crossover", "momentum", "sharpe", "max_drawdown", "probabilistic_sharpe",
           "deflated_sharpe", "expected_max_sharpe", "walk_forward", "permutation_pvalue",
           "cost_stress", "validate"]
