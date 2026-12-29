"""
Estimators against a volatility that is known in advance.

Prices are simulated as driftless Gaussian random walks in log price, 390
steps a day with no overnight gap, under a fixed seed. Each estimator's mean
over the trials is then compared with the volatility the walk was built with.

What to expect, and the tolerance asserted for it:

* Close-to-close is the sample standard deviation of 20 daily returns. Its
  only bias is the small-sample bias of a standard deviation, about 1% low,
  so its mean must sit within 5% of the truth.
* The range estimators (Parkinson, Garman-Klass, Rogers-Satchell and
  Yang-Zhang) read about 4-6% low, because a path watched in 390 discrete
  steps never quite reaches the high and low of the continuous path the
  formulas assume. Their means must sit between 8% low and the truth itself.

The same bands apply on both scales (per year and per bar) and at every
volatility level, including levels that the calculator labels as low and
high volatility regimes.
"""

import io
import re
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pytest

from ohlc_volatility import VolatilityCalculator


SEED = 20261229
TRIALS = 300
DAYS = 40
STEPS_PER_DAY = 390
PERIOD = 20
TRADING_DAYS = 252

CURRENT_KEYS = {
    "close_to_close": "current_cc_vol",
    "parkinson": "current_parkinson",
    "garman_klass": "current_gk",
    "rogers_satchell": "current_rs",
    "yang_zhang": "current_yz",
}
RANGE_ESTIMATORS = ["parkinson", "garman_klass", "rogers_satchell", "yang_zhang"]

# Allowed mean estimate as a fraction of the true volatility
BANDS = {
    "close_to_close": (0.95, 1.05),
    "parkinson": (0.92, 1.00),
    "garman_klass": (0.92, 1.00),
    "rogers_satchell": (0.92, 1.00),
    "yang_zhang": (0.92, 1.00),
}

# True volatility per year, and the signal each level should produce.
# 8% and 60% a year sit in the calculator's low and high regimes.
LEVELS = {
    0.08: "low_volatility",
    0.20: "medium_volatility",
    0.60: "high_volatility",
}


@pytest.fixture(scope="module")
def calculator():
    return VolatilityCalculator()


@pytest.fixture(scope="module")
def unit_bars():
    """Daily log-price bars of walks whose volatility is 1 per day.

    Returns open, high, low and close arrays shaped (TRIALS, DAYS). Each day
    opens where the day before closed.
    """
    rng = np.random.default_rng(SEED)
    steps = rng.normal(
        0.0, 1.0 / np.sqrt(STEPS_PER_DAY), (TRIALS, DAYS * STEPS_PER_DAY)
    )
    walk = np.concatenate(
        [np.zeros((TRIALS, 1)), np.cumsum(steps, axis=1)], axis=1
    )
    in_day = (
        np.arange(DAYS)[:, None] * STEPS_PER_DAY
        + np.arange(STEPS_PER_DAY + 1)[None, :]
    )
    days = walk[:, in_day]
    return days[..., 0], days.max(axis=2), days.min(axis=2), days[..., -1]


def prices_at(unit_bars, annual_volatility, trial):
    """OHLC prices of one trial, scaled to the given volatility per year."""
    daily = annual_volatility / np.sqrt(TRADING_DAYS)
    return tuple(100.0 * np.exp(daily * bars[trial]) for bars in unit_bars)


@pytest.fixture(scope="module")
def enhanced_results(calculator, unit_bars):
    """Enhanced historical volatility of every trial, level and scale."""
    results = {}
    for annual in LEVELS:
        for annualize in (True, False):
            runs = []
            for trial in range(TRIALS):
                o, h, l, c = prices_at(unit_bars, annual, trial)
                runs.append(
                    calculator.calculate_enhanced_historical_volatility(
                        c,
                        high_data=h,
                        low_data=l,
                        open_data=o,
                        period=PERIOD,
                        annualize=annualize,
                    )
                )
            results[(annual, annualize)] = runs
    return results


def assert_in_band(name, mean_estimate, truth):
    low, high = BANDS[name]
    ratio = mean_estimate / truth
    assert low <= ratio <= high, (
        f"{name}: mean {mean_estimate:.5f} is {ratio:.3f} of the true "
        f"{truth:.5f}, outside {low:.2f}-{high:.2f}"
    )


class TestEnhancedHistoricalVolatility:
    """calculate_enhanced_historical_volatility against a known volatility."""

    @pytest.mark.parametrize("annual", list(LEVELS))
    @pytest.mark.parametrize("annualize", [True, False])
    def test_every_estimator_recovers_the_known_volatility(
        self, enhanced_results, annual, annualize
    ):
        truth = annual if annualize else annual / np.sqrt(TRADING_DAYS)
        runs = enhanced_results[(annual, annualize)]

        for name, key in CURRENT_KEYS.items():
            mean_estimate = np.mean([run[key] for run in runs])
            assert_in_band(name, mean_estimate, truth)

    @pytest.mark.parametrize("annual", list(LEVELS))
    def test_annualize_moves_every_estimator_by_the_same_factor(
        self, enhanced_results, annual
    ):
        factor = np.sqrt(TRADING_DAYS)
        for per_year, per_bar in zip(
            enhanced_results[(annual, True)], enhanced_results[(annual, False)]
        ):
            assert per_year["annualized"] is True
            assert per_bar["annualized"] is False
            for name, key in CURRENT_KEYS.items():
                assert per_year[key] == pytest.approx(per_bar[key] * factor)
                np.testing.assert_allclose(
                    per_year[name], per_bar[name] * factor, equal_nan=True
                )

    @pytest.mark.parametrize("annual", list(LEVELS))
    def test_estimators_agree_with_each_other(self, enhanced_results, annual):
        means = [
            np.mean([run[key] for run in enhanced_results[(annual, True)]])
            for key in CURRENT_KEYS.values()
        ]
        assert max(means) / min(means) < 1.08

    def test_efficiency_scores_rank_range_estimators_above_close_to_close(
        self, enhanced_results
    ):
        runs = enhanced_results[(0.20, True)]
        mean_score = {
            name: np.mean([run["efficiency_scores"][name] for run in runs])
            for name in CURRENT_KEYS
        }
        # Textbook efficiency against close-to-close is about 5 for
        # Parkinson and 7 for Garman-Klass; 2 is a deliberately loose floor.
        for name in RANGE_ESTIMATORS:
            assert mean_score[name] > 2 * mean_score["close_to_close"], name

        best = Counter(run["best_estimator"] for run in runs)
        assert best["close_to_close"] < 0.1 * TRIALS

    def test_efficiency_scores_do_not_depend_on_scale_or_level(
        self, enhanced_results
    ):
        reference = enhanced_results[(0.20, True)]
        for key in [(0.20, False), (0.08, True), (0.60, True)]:
            for run, ref in zip(enhanced_results[key][:25], reference[:25]):
                assert run["best_estimator"] == ref["best_estimator"]
                for name, score in ref["efficiency_scores"].items():
                    assert run["efficiency_scores"][name] == pytest.approx(
                        score, rel=1e-6
                    )

    @pytest.mark.parametrize("annual, expected", list(LEVELS.items()))
    def test_signal_follows_the_volatility_not_the_scale(
        self, enhanced_results, annual, expected
    ):
        per_year = [r["volatility_signal"] for r in enhanced_results[(annual, True)]]
        per_bar = [r["volatility_signal"] for r in enhanced_results[(annual, False)]]

        assert per_year == per_bar
        assert Counter(per_year)[expected] > 0.9 * TRIALS


class TestSingleBarFormulas:
    """Each range estimator against its formula worked by hand."""

    O, H, L, C = 100.0, 110.0, 95.0, 105.0

    @pytest.fixture
    def result(self):
        # Identical bars, so every rolling mean equals the one-bar value
        n = 25
        return VolatilityCalculator().calculate_enhanced_historical_volatility(
            np.full(n, self.C),
            high_data=np.full(n, self.H),
            low_data=np.full(n, self.L),
            open_data=np.full(n, self.O),
            period=PERIOD,
            annualize=False,
        )

    def test_parkinson(self, result):
        variance = np.log(self.H / self.L) ** 2 / (4 * np.log(2))
        assert result["current_parkinson"] == pytest.approx(np.sqrt(variance))

    def test_garman_klass(self, result):
        variance = (
            0.5 * np.log(self.H / self.L) ** 2
            - (2 * np.log(2) - 1) * np.log(self.C / self.O) ** 2
        )
        assert result["current_gk"] == pytest.approx(np.sqrt(variance))

    def test_rogers_satchell(self, result):
        variance = np.log(self.H / self.C) * np.log(self.H / self.O) + np.log(
            self.L / self.C
        ) * np.log(self.L / self.O)
        assert result["current_rs"] == pytest.approx(np.sqrt(variance))


class TestRealizedVolatilityModels:
    """calculate_realized_volatility_models against a known volatility."""

    @pytest.mark.parametrize("with_open", [True, False])
    def test_every_estimator_recovers_the_known_volatility(
        self, calculator, unit_bars, with_open
    ):
        annual = 0.20
        annualized = {name: [] for name in RANGE_ESTIMATORS}
        for trial in range(TRIALS):
            o, h, l, c = prices_at(unit_bars, annual, trial)
            result = calculator.calculate_realized_volatility_models(
                h, l, c, open_data=o if with_open else None
            )
            assert result["open_source"] == (
                "open_data" if with_open else "previous_close"
            )
            for name in RANGE_ESTIMATORS:
                annualized[name].append(result[name]["annualized"])

        for name in RANGE_ESTIMATORS:
            assert_in_band(name, np.mean(annualized[name]), annual)

    def test_annualized_is_root_of_mean_variance_times_252(
        self, calculator, unit_bars
    ):
        o, h, l, c = prices_at(unit_bars, 0.20, 0)
        result = calculator.calculate_realized_volatility_models(
            h, l, c, open_data=o
        )

        for name in RANGE_ESTIMATORS:
            estimator = result[name]
            mean_variance = np.nanmean(estimator["daily_estimates"])
            assert estimator["average_variance"] == pytest.approx(mean_variance)
            assert estimator["average_volatility"] == pytest.approx(
                np.sqrt(mean_variance)
            )
            assert estimator["annualized"] == pytest.approx(
                np.sqrt(mean_variance * TRADING_DAYS)
            )

    def test_garman_klass_uses_the_open(self, calculator, unit_bars):
        o, h, l, c = prices_at(unit_bars, 0.20, 0)
        result = calculator.calculate_realized_volatility_models(
            h, l, c, open_data=o
        )

        expected = (
            0.5 * np.log(h / l) ** 2
            - (2 * np.log(2) - 1) * np.log(c / o) ** 2
        )
        np.testing.assert_allclose(
            result["garman_klass"]["daily_estimates"], expected
        )


def test_readme_usage_example_runs():
    """The Usage example in the README runs exactly as written."""
    readme = Path(__file__).resolve().parents[1] / "README.md"
    usage = readme.read_text(encoding="utf-8").split("## Usage", 1)[1]
    code = re.search(r"```python\r?\n(.*?)```", usage, re.DOTALL).group(1)

    namespace = {}
    printed = io.StringIO()
    with redirect_stdout(printed):
        exec(compile(code, str(readme), "exec"), namespace)

    # The example's walk has a true volatility of 20% a year
    estimates = namespace["estimates"]
    assert len(estimates) == 5
    for name, value in estimates.items():
        assert 0.15 < value < 0.25, name
        assert name in printed.getvalue()

    assert "upper_band" in namespace["bands"]
    assert not namespace["verdict"]["garch_recommended"]
    assert "fit GARCH? False" in printed.getvalue()
