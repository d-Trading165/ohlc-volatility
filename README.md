# ohlc-volatility

[![tests](https://github.com/d-Trading165/ohlc-volatility/actions/workflows/tests.yml/badge.svg)](https://github.com/d-Trading165/ohlc-volatility/actions/workflows/tests.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A volatility calculation suite for OHLC(V) market data: the classical
range-based estimators, adaptive versions of the standard indicator family,
volatility-regime detection, and diagnostics for when GARCH-family models are
— and are not — the right tool.

Extracted from a larger private trading-research system, together with the
test suite written against it there.

## Why this exists

Close-to-close volatility throws away most of what a candle tells you. The
range-based estimators recover it, each under different assumptions:

| Estimator | Uses | Assumes |
|---|---|---|
| Parkinson (1980) | high, low | no drift, no overnight gaps |
| Garman–Klass (1980) | OHLC | no drift |
| Rogers–Satchell (1991) | OHLC | drift allowed |
| Yang–Zhang (2000) | OHLC + overnight | drift and gaps allowed |

Choosing between them is a modelling decision, so this package implements all
four side by side and lets the numbers disagree visibly. The second theme is
that **GARCH is a hypothesis, not a default**: `_assess_garch_appropriateness`
runs the diagnostics (volatility clustering, ARCH effects, distribution shape)
and the non-GARCH model set exists for the market types where those
diagnostics fail.

## Install

Requires Python 3.9+. Core calculations need only NumPy; a handful of
statistical methods (advanced risk metrics, jump detection) import SciPy
lazily at the call site.

```bash
git clone https://github.com/d-Trading165/ohlc-volatility.git
cd ohlc-volatility
pip install -e ".[dev]"
```

## Usage

```python
from ohlc_volatility import VolatilityCalculator

calc = VolatilityCalculator()

# Range-based estimators over OHLC arrays
result = calc.calculate_non_garch_market_models(
    open_prices, high_prices, low_prices, close_prices
)

# Adaptive indicator family over a close series
bands = calc.calculate(close_prices, method="adaptive_bollinger")

# Should you even fit GARCH to this series?
verdict = calc.calculate_advanced_garch_models(close_prices)
```

Methods follow a validate-then-calculate contract (`MathCalculator` base,
vendored in `base.py`): inputs are validated up front and raise
`ValidationError`; analysis-level methods catch downstream computation errors
and return them in the result payload rather than halting a pipeline mid-run.

## Testing

```bash
pytest -q
```

23 tests, including property-based tests (Hypothesis) that fuzz the
estimators across generated price paths. 21 of the 23 need only NumPy; the
remaining two exercise the SciPy-backed risk-metric and jump-detection paths
and are covered in CI, where SciPy is installed.

## Honest notes on scope

- **The surface area is large.** This calculator grew inside a research
  system and carries many analysis methods beyond the documented core
  (regime detection, breakout scoring, mean-reversion context, ensembles).
  They work and are exercised by the suite's calculate-path tests, but the
  four estimators and the GARCH diagnostics are the parts held to
  textbook-checkable standard. Treat the rest as research code.
- **Error-dict returns.** Analysis methods deliberately return
  `{"error": ...}` payloads instead of raising, so one failed sub-analysis
  cannot halt a batch. If you prefer exceptions, wrap the call.
- **Bands and thresholds are heuristic.** Regime labels and confidence
  scores are calibrated to the system this came from, not to a published
  benchmark.
- **No data handling.** Arrays in, dictionaries out; sourcing and aligning
  OHLC data is the caller's problem.

## License

MIT — see [LICENSE](LICENSE). Author: Daniel S. E. Hill.
