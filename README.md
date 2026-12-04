# strategy-validation-lab

A dependency-free Python toolkit for answering one question honestly: **is this trading idea real, or did I fool myself?**

Most backtests that look great are overfit: parameters tuned to the past, many variants tried and the best one kept, costs ignored. This lab runs any strategy through four independent checks plus a multiple-testing correction, and only passes ideas that survive all of them.

It ships with textbook example rules (momentum, moving-average crossover) and **synthetic** price data. It contains no real strategies and no market data.

## The checks

| Check | Question it answers |
|---|---|
| **Walk-forward** | Do parameters chosen on past data still work on the next, unseen window? Only out-of-sample pieces are scored. |
| **Sealed holdout** | Does the final configuration, chosen before the last slice of data is touched, work on that slice, run exactly once? |
| **Permutation test** | Does the strategy beat the same market with its returns shuffled? Shuffling keeps the return distribution but destroys real structure, so a result shuffled markets also produce is likely luck. |
| **Cost stress** | Does the edge survive 2x and 4x trading costs? |
| **Deflated Sharpe Ratio** | After accounting for how many variants were tried, sample length, skew and fat tails, how likely is the true Sharpe above what the best of N unskilled trials would reach by luck? (Bailey and Lopez de Prado) |

The verdict is PASS only if walk-forward Sharpe is positive, deflated Sharpe probability is above 0.95, the permutation p-value is below 0.05, the holdout is positive, and the edge survives 2x costs.

## Example

```
== planted trend ==
  best naive in-sample Sharpe :   3.85
  walk-forward Sharpe         :   3.98
  deflated Sharpe (prob.)     :  1.000
  permutation p-value         : 0.0099
  sealed holdout Sharpe       :   3.69
  VERDICT                     : PASS

== random walk ==
  best naive in-sample Sharpe :   0.31   (a careless backtest would report this)
  walk-forward Sharpe         :   0.01
  deflated Sharpe (prob.)     :  0.431
  permutation p-value         : 0.1188
  sealed holdout Sharpe       :  -0.00
  VERDICT                     : FAIL
```

The random walk "works" in a naive in-sample backtest and is correctly rejected. The planted effect passes every check.

## Built-in safeguards

- **No look-ahead by construction.** Strategies receive a read-only history view that raises an error on any access to a future bar; a test enforces it.
- **Positions earn the next bar.** The signal at bar t is held over t to t+1, and costs are charged on every position change.
- **Holdout is sealed.** The final parameters are fixed from the last walk-forward window before the holdout is run, once.
- **Deterministic.** All randomness goes through an injected `random.Random`, so results and tests are reproducible.

## Run it

Python 3.10+, standard library only.

```bash
python3 -m unittest discover -s tests -t .
python3 examples/demo.py
```

## Use your own rule

```python
from svlab import validate

def my_factory(lookback):
    def strategy(history):          # history = prices up to now, no future access
        ...
        return 1                    # -1 short, 0 flat, 1 long for the next bar
    return strategy

report = validate(prices, my_factory, grid=[(5,), (10,), (20,)])
print(report.verdict, report.deflated_sharpe, report.permutation_p)
```

## Limits (on purpose)

This is a validation harness, not a production backtester: one instrument, bar-level fills, flat costs in basis points. Extensions worth adding: block bootstrap for autocorrelated returns, slippage models by volatility, multi-asset portfolios, and combinatorial purged cross-validation.

## License

MIT
