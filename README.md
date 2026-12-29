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
import numpy as np
from ohlc_volatility import VolatilityCalculator

# Example data: 250 daily bars cut from a driftless random walk whose true
# volatility is 20% a year. Any four equal-length OHLC arrays work the same.
rng = np.random.default_rng(0)
ticks = rng.normal(0, 0.20 / np.sqrt(252 * 390), 250 * 390)
log_price = (np.log(100) + np.cumsum(ticks)).reshape(250, 390)
open_prices = np.exp(log_price[:, 0])
high_prices = np.exp(log_price.max(axis=1))
low_prices = np.exp(log_price.min(axis=1))
close_prices = np.exp(log_price[:, -1])

calc = VolatilityCalculator()

# Range-based estimators over OHLC arrays, side by side on one scale:
# volatility per year by default, per bar with annualize=False
result = calc.calculate_enhanced_historical_volatility(
    close_prices,
    high_data=high_prices,
    low_data=low_prices,
    open_data=open_prices,
    period=20,
)
estimates = {
    "close-to-close": result["current_cc_vol"],
    "Parkinson": result["current_parkinson"],
    "Garman-Klass": result["current_gk"],
    "Rogers-Satchell": result["current_rs"],
    "Yang-Zhang": result["current_yz"],
}
for name, value in estimates.items():
    print(f"{name:16s}{value:.3f}")

# Adaptive indicator family over a close series
indicators = calc.calculate(close_prices)
bands = indicators["bollinger_bands"]

# Should you even fit GARCH to this series?
verdict = calc.calculate_arch_effect_detection(close_prices)
print("fit GARCH?", bool(verdict["garch_recommended"]))
```

```text
close-to-close  0.168
Parkinson       0.175
Garman-Klass    0.177
Rogers-Satchell 0.181
Yang-Zhang      0.179
fit GARCH? False
```

The five estimates of the latest 20-bar window sit together, a little under
the true 0.20, and the GARCH verdict is `False`, as it should be for a random
walk with constant volatility. A 20-bar window is a small sample: this one
happens to read low. Averaged over many simulated paths the estimators read
0.94 to 0.99 of the true value (`tests/test_known_volatility.py`), the range
estimators a few percent low because a path sampled in discrete steps never
quite reaches its true high and low.

Methods follow a validate-then-calculate contract (`MathCalculator` base,
vendored in `base.py`): inputs are validated up front and raise
`ValidationError`; analysis-level methods catch downstream computation errors
and return them in the result payload rather than halting a pipeline mid-run.

## Testing

```bash
pytest -q
```

48 tests, including property-based tests (Hypothesis) that fuzz the
estimators across generated price paths. 46 of the 48 need only NumPy; the
remaining two exercise the SciPy-backed risk-metric and jump-detection paths
and are covered in CI, where SciPy is installed.

`tests/test_known_volatility.py` holds the estimators to a number: it
simulates driftless prices with a known volatility under a fixed seed and
asserts that the mean of each estimator, per year and per bar, lands within
a stated tolerance of it. It also runs the Usage example above as written.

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
