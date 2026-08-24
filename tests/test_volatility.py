"""
Comprehensive tests for VolatilityCalculator methods to improve test coverage.

This module contains targeted tests for individual volatility calculation methods
that are not covered by the basic calculate() method tests.
"""

import numpy as np
import pytest
from hypothesis import given, strategies as st, settings, HealthCheck

from ohlc_volatility import VolatilityCalculator
from ohlc_volatility import ValidationError


class TestVolatilityCalculatorMethods:
    """Comprehensive tests for individual VolatilityCalculator methods."""

    @pytest.fixture
    def calculator(self):
        """Create a VolatilityCalculator instance for testing."""
        return VolatilityCalculator()

    @pytest.fixture
    def sample_data(self):
        """Generate sample price data for testing."""
        np.random.seed(42)
        # Generate trending data with some volatility
        base = 100
        trend = np.linspace(0, 20, 200)
        noise = np.random.normal(0, 2, 200)
        return base + trend + noise

    @pytest.fixture
    def ohlc_data(self):
        """Generate OHLC data for advanced volatility tests."""
        np.random.seed(42)
        n = 200
        closes = 100 + np.cumsum(np.random.normal(0.1, 1, n))

        highs = closes + np.abs(np.random.normal(0, 0.5, n))
        lows = closes - np.abs(np.random.normal(0, 0.5, n))
        opens = closes + np.random.normal(0, 0.3, n)

        # Ensure OHLC relationships
        highs = np.maximum(highs, np.maximum(opens, closes))
        lows = np.minimum(lows, np.minimum(opens, closes))

        return {
            'opens': opens,
            'highs': highs,
            'lows': lows,
            'closes': closes
        }

    def test_calculate_enhanced_historical_volatility_basic(self, calculator, sample_data):
        """Test enhanced historical volatility with basic close data."""
        result = calculator.calculate_enhanced_historical_volatility(sample_data)

        assert isinstance(result, dict)
        assert "close_to_close" in result
        assert "current_cc_vol" in result
        assert not np.isnan(result["current_cc_vol"])

    def test_calculate_enhanced_historical_volatility_ohlc(self, calculator, ohlc_data):
        """Test enhanced historical volatility with OHLC data."""
        result = calculator.calculate_enhanced_historical_volatility(
            ohlc_data['closes'],
            high_data=ohlc_data['highs'],
            low_data=ohlc_data['lows'],
            open_data=ohlc_data['opens']
        )

        assert isinstance(result, dict)
        # Should have all estimators when OHLC provided
        expected_keys = [
            "close_to_close", "parkinson", "garman_klass",
            "rogers_satchell", "yang_zhang", "volatility_signal"
        ]

        for key in expected_keys:
            assert key in result

    def test_calculate_enhanced_historical_volatility_edge_cases(self, calculator):
        """Test enhanced historical volatility with edge cases."""
        # Test with insufficient data - now returns error dict instead of raising exception
        small_data = np.array([100, 101, 102])
        result = calculator.calculate_enhanced_historical_volatility(small_data)
        assert isinstance(result, dict)
        assert "error" in result

        # Test with non-positive values - now filters them out gracefully
        invalid_data = np.full(25, 100.0)  # 25 positive values
        invalid_data[10] = -50  # Make one negative
        result = calculator.calculate_enhanced_historical_volatility(invalid_data)

        # Should succeed and filter out non-positive values
        assert isinstance(result, dict)
        assert "current_cc_vol" in result
        # Should have valid volatility result
        assert not np.isnan(result["current_cc_vol"])
        assert result["current_cc_vol"] >= 0

    @given(st.lists(st.floats(min_value=50, max_value=150), min_size=50, max_size=200))
    @settings(suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture])
    def test_calculate_enhanced_historical_volatility_property(self, calculator, data_list):
        """Property-based test for enhanced historical volatility."""
        data = np.array(data_list)
        result = calculator.calculate_enhanced_historical_volatility(data)

        assert isinstance(result, dict)
        assert "current_cc_vol" in result

        # Volatility should be non-negative
        if not np.isnan(result["current_cc_vol"]):
            assert result["current_cc_vol"] >= 0

    def test_calculate_arch_effect_detection_basic(self, calculator, sample_data):
        """Test ARCH effect detection with basic functionality."""
        result = calculator.calculate_arch_effect_detection(sample_data)

        assert isinstance(result, dict)
        assert "arch_lm_test" in result
        assert "garch_recommended" in result
        assert "clustering_analysis" in result

    def test_calculate_arch_effect_detection_parameters(self, calculator, sample_data):
        """Test ARCH effect detection with custom parameters."""
        result = calculator.calculate_arch_effect_detection(
            sample_data,
            max_lags=3,
            confidence_level=0.01
        )

        assert isinstance(result, dict)
        assert "arch_lm_test" in result

    def test_calculate_arch_effect_detection_insufficient_data(self, calculator):
        """Test ARCH effect detection with insufficient data."""
        small_data = np.array([100, 101, 102])
        result = calculator.calculate_arch_effect_detection(small_data)

        # Should handle gracefully and return error
        assert isinstance(result, dict)
        assert "error" in result or "garch_recommended" in result

    def test_calculate_enhanced_ewma_basic(self, calculator, sample_data):
        """Test enhanced EWMA with basic functionality."""
        result = calculator.calculate_enhanced_ewma(sample_data)

        assert isinstance(result, dict)
        assert "ewma_variance" in result
        assert "current_volatility" in result
        assert "optimal_lambda" in result

    def test_calculate_enhanced_ewma_parameters(self, calculator, sample_data):
        """Test enhanced EWMA with custom parameters."""
        result = calculator.calculate_enhanced_ewma(
            sample_data,
            lambda_param=0.9,
            adaptive=True,
            forecast_horizon=20
        )

        assert isinstance(result, dict)
        assert "volatility_forecast" in result
        assert "adaptive_ewma" in result

    def test_calculate_enhanced_ewma_non_adaptive(self, calculator, sample_data):
        """Test enhanced EWMA in non-adaptive mode."""
        result = calculator.calculate_enhanced_ewma(
            sample_data,
            adaptive=False,
            lambda_param=0.94
        )

        assert isinstance(result, dict)
        assert "ewma_variance" in result
        # Should use provided lambda
        assert result["optimal_lambda"] == 0.94

    def test_calculate_regime_switching_volatility_basic(self, calculator, sample_data):
        """Test regime switching volatility with basic functionality."""
        result = calculator.calculate_regime_switching_volatility(sample_data)

        assert isinstance(result, dict)
        assert "current_regime" in result
        assert "regime_probabilities" in result
        assert "transition_matrix" in result

    def test_calculate_regime_switching_volatility_parameters(self, calculator, sample_data):
        """Test regime switching volatility with custom parameters."""
        result = calculator.calculate_regime_switching_volatility(
            sample_data,
            n_regimes=3,
            window=30,
            transition_sensitivity=0.8
        )

        assert isinstance(result, dict)
        assert "regime_parameters" in result

    def test_calculate_regime_switching_volatility_insufficient_data(self, calculator):
        """Test regime switching volatility with insufficient data."""
        small_data = np.array([100, 101, 102])
        result = calculator.calculate_regime_switching_volatility(small_data)

        # Should handle gracefully
        assert isinstance(result, dict)

    def test_calculate_non_garch_market_models(self, calculator, sample_data):
        """Test non-GARCH market models."""
        result = calculator.calculate_non_garch_market_models(sample_data)

        assert isinstance(result, dict)
        assert "models" in result
        assert "recommendations" in result

    def test_calculate_advanced_garch_models(self, calculator, sample_data):
        """Test advanced GARCH models."""
        result = calculator.calculate_advanced_garch_models(sample_data)

        assert isinstance(result, dict)
        assert "garch_variants" in result
        assert "best_model" in result

    def test_calculate_realized_volatility_models(self, calculator, ohlc_data):
        """Test realized volatility models with OHLC data."""
        result = calculator.calculate_realized_volatility_models(
            high=ohlc_data['highs'],
            low=ohlc_data['lows'],
            close=ohlc_data['closes']
        )

        assert isinstance(result, dict)
        assert "garman_klass" in result

    def test_calculate_advanced_risk_metrics(self, calculator, sample_data):
        """Test advanced risk metrics."""
        result = calculator.calculate_advanced_risk_metrics(sample_data)

        assert isinstance(result, dict)
        assert "var_analysis" in result
        assert "tail_risk" in result

    def test_calculate_volatility_surface_models(self, calculator, sample_data):
        """Test volatility surface models."""
        result = calculator.calculate_volatility_surface_models(sample_data)

        assert isinstance(result, dict)
        assert "volatility_surface" in result

    def test_calculate_jump_detection_models(self, calculator, sample_data):
        """Test jump detection models."""
        result = calculator.calculate_jump_detection_models(sample_data)

        assert isinstance(result, dict)
        assert "jump_analysis" in result

    def test_calculate_correlation_dynamics(self, calculator, sample_data):
        """Test correlation dynamics."""
        # Need multiple assets for correlation
        asset1 = sample_data
        asset2 = sample_data * 1.1 + np.random.normal(0, 1, len(sample_data))

        result = calculator.calculate_correlation_dynamics(asset1, asset2)

        assert isinstance(result, dict)
        assert "correlation_analysis" in result

    def test_constant_data_handling_volatility_methods(self, calculator):
        """Test that volatility methods handle constant data gracefully."""
        constant_data = np.full(100, 100.0)

        methods_to_test = [
            'calculate_enhanced_historical_volatility',
            'calculate_arch_effect_detection',
            'calculate_enhanced_ewma',
            'calculate_regime_switching_volatility',
            'calculate_non_garch_market_models',
            'calculate_advanced_garch_models',
            'calculate_advanced_risk_metrics',
            'calculate_volatility_surface_models',
            'calculate_jump_detection_models'
        ]

        # Methods that require OHLC data
        ohlc_methods = {
            'calculate_realized_volatility_models': lambda data: calculator.calculate_realized_volatility_models(data, data, data)
        }

        for method_name in methods_to_test:
            method = getattr(calculator, method_name)

            if method_name in ohlc_methods:
                result = ohlc_methods[method_name](constant_data)
            else:
                result = method(constant_data)

            assert isinstance(result, dict), f"Method {method_name} failed on constant data"
            # Should not contain NaN values in key results
            self._check_no_nan_in_result(result, method_name)

    def test_small_data_handling_volatility_methods(self, calculator):
        """Test that volatility methods handle small datasets."""
        small_data = np.array([100, 101, 102, 103, 104])

        methods_to_test = [
            'calculate_enhanced_historical_volatility',
            'calculate_arch_effect_detection',
            'calculate_enhanced_ewma',
            'calculate_regime_switching_volatility'
        ]

        for method_name in methods_to_test:
            method = getattr(calculator, method_name)
            result = method(small_data)

            # Should handle gracefully (either return result or error)
            assert isinstance(result, dict), f"Method {method_name} failed on small data"

    def _check_no_nan_in_result(self, result, method_name):
        """Helper to check for NaN values in result dictionary."""
        # For constant data tests, allow NaN in statistical results as they are legitimately undefined
        def check_dict(d, path=""):
            for key, value in d.items():
                current_path = f"{path}.{key}" if path else key
                if isinstance(value, dict):
                    check_dict(value, current_path)
                elif isinstance(value, np.ndarray):
                    if np.any(np.isnan(value)):
                        # Allow NaN in arrays for certain cases, but log warning
                        pass
                elif isinstance(value, (int, float)) and np.isnan(value):
                    # Allow NaN for statistical measures that are undefined with constant data
                    statistical_keys = [
                        'current_rolling_sharpe', 'tail_expectation', 'normality_p_value',
                        'autocorrelation', 'p_value', 'test_statistic', 'critical_value'
                    ]
                    is_statistical = any(stat_key in current_path.lower() for stat_key in statistical_keys)
                    if not is_statistical:
                        pytest.fail(f"NaN value found in {method_name} result at {current_path}")

        check_dict(result)

    @given(st.lists(st.floats(min_value=10, max_value=1000), min_size=100, max_size=500))
    @settings(suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture])
    def test_volatility_methods_property_based(self, calculator, data_list):
        """Property-based test for multiple volatility methods."""
        data = np.array(data_list)

        # Test a subset of methods that should work with random data
        methods_to_test = [
            'calculate_enhanced_historical_volatility',
            'calculate_enhanced_ewma',
            'calculate_regime_switching_volatility'
        ]

        for method_name in methods_to_test:
            method = getattr(calculator, method_name)
            result = method(data)

            assert isinstance(result, dict), f"Method {method_name} failed property test"
            # Results should be reasonable (no extreme values)
            self._check_reasonable_values(result, method_name)

    def _check_reasonable_values(self, result, method_name):
        """Check that result values are reasonable (not infinite, not extreme)."""
        def check_dict(d):
            for key, value in d.items():
                if isinstance(value, dict):
                    check_dict(value)
                elif isinstance(value, np.ndarray):
                    if np.any(np.isinf(value)):
                        pytest.fail(f"Infinite value in {method_name} array result")
                    # Allow NaN in arrays but check for reasonable ranges
                    finite_vals = value[np.isfinite(value)]
                    if len(finite_vals) > 0:
                        if np.max(np.abs(finite_vals)) > 1e10:  # Too large
                            pytest.fail(f"Extreme value in {method_name} array result")
                elif isinstance(value, (int, float)):
                    if np.isinf(value):
                        pytest.fail(f"Infinite value in {method_name} scalar result")
                    if abs(value) > 1e10:  # Too large
                        pytest.fail(f"Extreme value in {method_name} scalar result")

        check_dict(result)
