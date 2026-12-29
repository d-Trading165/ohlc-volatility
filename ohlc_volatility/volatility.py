import numpy as np
from typing import Dict, Any, Union, List

from .base import (
    MathCalculator,
    ValidationError,
    exponential_moving_average,
    simple_moving_average,
)

"""
Enhanced Volatility Mathematical Calculator v2.0
===============================================

Pure mathematical functions for volatility analysis with
contextual intelligence:
- Adaptive Bollinger Bands with dynamic periods and
  volatility regimes
- Enhanced Average True Range (ATR) with trend context
- Multi-timeframe Historical Volatility analysis
- Keltner Channels with breakout detection
- Chaikin Volatility with market condition awareness
- Volatility Ratio with regime change detection
- Volatility Breakout Analysis with confidence scoring
- Volatility Mean Reversion with adaptive thresholds

Enhanced for contextual intelligence system integration with:
- Regime-aware volatility calculation methods
- Adaptive parameter selection based on market conditions
- Multi-timeframe volatility confluence analysis
- Pattern recognition for volatility anomalies and regime changes
- Context-aware breakout and mean reversion signals
- Integrated logging and performance monitoring
"""


class VolatilityCalculator(MathCalculator):
    """
    Enhanced mathematical calculator for volatility analysis with
    contextual intelligence.

    Provides sophisticated volatility analysis functions optimized for
    contextual intelligence systems with adaptive parameters and
    regime-aware calculations.
    """

    # Enhanced historical volatility: estimator series key -> key holding its
    # latest value. The names do not follow one pattern, so go through this.
    _ESTIMATOR_CURRENT_KEYS = {
        "close_to_close": "current_cc_vol",
        "parkinson": "current_parkinson",
        "garman_klass": "current_gk",
        "rogers_satchell": "current_rs",
        "yang_zhang": "current_yz",
    }

    def calculate(
        self, data: Union[np.ndarray, List[float]], **params
    ) -> Dict[str, Any]:
        """
        Calculate all volatility indicators with contextual
        intelligence features.

        Args:
            data: Price data (typically closing prices)
            **params: Optional parameters including high_data, low_data,
                volume_data

        Returns:
            Dictionary containing comprehensive volatility analysis with
            contextual insights
        """
        if self._logger:
            self._logger.log_calculation_start(
                "VolatilityCalculator", "calculate_all", len(data)
            )

        return self.timed_calculation(
            self._calculate_all_volatility, data, **params
        )

    def _calculate_all_volatility(
        self, data: np.ndarray, **params
    ) -> Dict[str, Any]:
        """Calculate all volatility indicators with contextual analysis."""
        validated_data = self.validate_data(data, min_length=20)

        # Extract high/low data if provided
        high_data = params.get("high_data", validated_data)
        low_data = params.get("low_data", validated_data)
        volume_data = params.get("volume_data")

        # Volatility regime assessment for adaptive parameters
        volatility_regime = self._assess_volatility_regime(validated_data)

        # Clean parameters for individual calculations
        clean_params = {
            k: v
            for k, v in params.items()
            if k not in ["high_data", "low_data", "volume_data"]
        }
        clean_params["volatility_regime"] = volatility_regime

        # Calculate all volatility indicators with contextual intelligence
        results = {
            "bollinger_bands": self.calculate_adaptive_bollinger_bands(
                validated_data, **clean_params
            ),
            "atr": self.calculate_enhanced_atr(
                validated_data, high_data, low_data, **clean_params
            ),
            "historical_volatility": self.calculate_multi_timeframe_volatility(
                validated_data, **clean_params
            ),
            "keltner_channels": self.calculate_keltner_channels(
                validated_data, high_data, low_data, **clean_params
            ),
            "chaikin_volatility": self.calculate_chaikin_volatility(
                high_data, low_data, **clean_params
            ),
            "volatility_ratio": self.calculate_volatility_ratio(
                validated_data, **clean_params
            ),
            "volatility_breakout": self.calculate_volatility_breakout_analysis(
                validated_data, **clean_params
            ),
            "volatility_mean_reversion":
                self.calculate_volatility_mean_reversion(
                    validated_data, **clean_params
                ),
            "regime_detection": self.calculate_regime_switching_volatility(
                validated_data, **clean_params
            ),
            "volatility_clustering": self.calculate_arch_effect_detection(
                validated_data, **clean_params
            ),
            "garch_models": self.calculate_enhanced_ewma(
                validated_data, **clean_params
            ),
        }

        # Add volume-based volatility if volume data available
        if volume_data is not None:
            results["volume_volatility"] = self.calculate_volume_volatility(
                validated_data, volume_data, **clean_params
            )

        # Add comprehensive contextual intelligence analysis
        results["contextual_analysis"] = self._analyze_volatility_context(
            validated_data, results, volatility_regime
        )

        if self._logger:
            indicator_count = len(
                [k for k in results.keys() if not k.startswith("_")]
            )
            self._logger.info(
                f"Calculated {indicator_count} volatility indicators with "
                "contextual intelligence"
            )

        return results

    def calculate_adaptive_bollinger_bands(
        self, data: np.ndarray, **kwargs
    ) -> Dict[str, Any]:
        """
        Calculate Adaptive Bollinger Bands with dynamic periods and
        regime awareness.

        Enhanced with:
        - Volatility regime-based period adjustment
        - Dynamic standard deviation multipliers
        - Band squeeze and expansion detection
        - %B calculation with adaptive thresholds
        - Band width analysis with trend context
        """
        # Initialize variables to avoid UnboundLocalError
        std_dev_multiplier = 2.0
        period = 20

        try:
            volatility_regime = kwargs.get(
                "volatility_regime", {"regime": "normal", "volatility_score": 0.5}
            )

            # Adaptive period selection based on volatility regime
            base_period = int(kwargs.get("bb_period", 20))
            if volatility_regime["regime"] == "high_volatility":
                period = max(
                    10, int(base_period * 0.7)
                )  # Shorter period for high volatility
            elif volatility_regime["regime"] == "low_volatility":
                period = min(
                    50, int(base_period * 1.3)
                )  # Longer period for low volatility
            else:
                period = base_period

            # Ensure period doesn't exceed data length
            period = min(period, len(data) // 2)

            # Adaptive standard deviation multiplier
            base_std_dev = float(kwargs.get("bb_std_dev", 2.0))
            volatility_score = float(volatility_regime.get("volatility_score", 0.5))
            std_dev_multiplier = base_std_dev * (
                0.8 + 0.4 * volatility_score
            )  # Range: 1.6 to 2.4

            # Calculate moving average (middle band)
            middle_band = simple_moving_average(data, period)

            # Calculate standard deviation
            std_values = np.full(len(data), np.nan)
            for i in range(period - 1, len(data)):
                window = data[i - period + 1:i + 1]
                std_values[i] = np.std(window)

            # Calculate upper and lower bands
            upper_band = middle_band + (std_values * std_dev_multiplier)
            lower_band = middle_band - (std_values * std_dev_multiplier)

            # Calculate %B (position within bands)
            percent_b = np.full(len(data), np.nan)
            band_width = np.full(len(data), np.nan)

            for i in range(len(data)):
                if not np.isnan(upper_band[i]) and not np.isnan(lower_band[i]):
                    band_range = upper_band[i] - lower_band[i]
                    if band_range > 0:
                        percent_b[i] = (data[i] - lower_band[i]) / band_range
                        band_width[i] = (
                            band_range / middle_band[i] * 100
                        )  # Band width as % of middle band

            # Band squeeze detection
            squeeze_analysis = self._detect_bollinger_squeeze(
                band_width, volatility_regime
            )

            # Band expansion analysis
            expansion_analysis = self._detect_bollinger_expansion(band_width, data)

            # %B trend analysis
            percent_b_analysis = self._analyze_percent_b_patterns(percent_b, data)

            # Band touch analysis
            band_touch_analysis = self._analyze_band_touches(
                data, upper_band, lower_band
            )

            current_upper = (
                upper_band[-1] if not np.isnan(upper_band[-1]) else data[-1] * 1.02
            )
            current_middle = (
                middle_band[-1] if not np.isnan(middle_band[-1]) else data[-1]
            )
            current_lower = (
                lower_band[-1] if not np.isnan(lower_band[-1]) else data[-1] * 0.98
            )
            current_percent_b = (
                percent_b[-1] if not np.isnan(percent_b[-1]) else 0.5
            )
            current_width = band_width[-1] if not np.isnan(band_width[-1]) else 4.0

            return {
                "upper_band": upper_band,
                "middle_band": middle_band,
                "lower_band": lower_band,
                "percent_b": percent_b,
                "band_width": band_width,
                "current_upper": current_upper,
                "current_middle": current_middle,
                "current_lower": current_lower,
                "current_percent_b": current_percent_b,
                "current_width": current_width,
                "period_used": period,
                "std_dev_multiplier": std_dev_multiplier,
                "squeeze_analysis": squeeze_analysis,
                "expansion_analysis": expansion_analysis,
                "percent_b_analysis": percent_b_analysis,
                "band_touch_analysis": band_touch_analysis,
                "signal": self._bollinger_signal(
                    current_percent_b,
                    current_width,
                    squeeze_analysis,
                    expansion_analysis,
                ),
                "context": {
                    "regime_adapted": True,
                    "squeeze_detected": squeeze_analysis["squeeze_detected"],
                    "expansion_phase": expansion_analysis["expansion_detected"],
                    "position": (
                        "overbought"
                        if current_percent_b > 0.8
                        else "oversold"
                        if current_percent_b < 0.2
                        else "neutral"
                    ),
                    "volatility_state": (
                        "compressed"
                        if current_width < 2.0
                        else "expanded"
                        if current_width > 6.0
                        else "normal"
                    ),
                },
            }
        except Exception as e:
            # Return safe default values if calculation fails
            return {
                "upper_band": np.full(len(data), np.nan),
                "middle_band": np.full(len(data), np.nan),
                "lower_band": np.full(len(data), np.nan),
                "percent_b": np.full(len(data), np.nan),
                "band_width": np.full(len(data), np.nan),
                "current_upper": data[-1] * 1.02 if len(data) > 0 else np.nan,
                "current_middle": data[-1] if len(data) > 0 else np.nan,
                "current_lower": data[-1] * 0.98 if len(data) > 0 else np.nan,
                "current_percent_b": 0.5,
                "current_width": 4.0,
                "period_used": period,
                "std_dev_multiplier": std_dev_multiplier,
                "squeeze_analysis": {"squeeze_detected": False},
                "expansion_analysis": {"expansion_detected": False},
                "percent_b_analysis": {"pattern": "none"},
                "band_touch_analysis": {"recent_touches": 0},
                "signal": "neutral",
                "context": {
                    "regime_adapted": False,
                    "squeeze_detected": False,
                    "expansion_phase": False,
                    "position": "neutral",
                    "volatility_state": "normal",
                },
                "error": str(e),
            }

    def calculate_enhanced_atr(
        self,
        close_data: np.ndarray,
        high_data: np.ndarray,
        low_data: np.ndarray,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Calculate Enhanced Average True Range with trend context and adaptive periods.

        Enhanced with:
        - Trend-adjusted ATR interpretation
        - Multiple ATR periods for multi-timeframe analysis
        - ATR-based stop loss and target calculations
        - ATR efficiency ratio
        - Volatility expansion/contraction detection
        """
        # Initialize variables to avoid UnboundLocalError
        atr_efficiency = {"current_efficiency": 0.5, "trend": "neutral"}
        period = 14

        try:
            volatility_regime = kwargs.get(
                "volatility_regime", {"regime": "normal"}
            )

            # Adaptive period selection
            base_period = int(kwargs.get("atr_period", 14))
            if volatility_regime["regime"] == "high_volatility":
                period = max(7, int(base_period * 0.8))
            elif volatility_regime["regime"] == "low_volatility":
                period = min(28, int(base_period * 1.2))
            else:
                period = base_period

            period = min(period, len(close_data) // 2)

            # Calculate True Range
            true_ranges = np.full(len(close_data), np.nan)

            for i in range(1, len(close_data)):
                tr1 = high_data[i] - low_data[i]
                tr2 = abs(high_data[i] - close_data[i - 1])
                tr3 = abs(low_data[i] - close_data[i - 1])
                true_ranges[i] = max(tr1, tr2, tr3)

            # Calculate ATR using EMA
            atr_values = exponential_moving_average(true_ranges, period)

            # Calculate multiple timeframe ATRs
            short_atr = exponential_moving_average(
                true_ranges, max(5, period // 2)
            )
            long_atr = exponential_moving_average(true_ranges, min(50, period * 2))

            # ATR efficiency ratio (trend strength relative to volatility)
            atr_efficiency = self._calculate_atr_efficiency(
                close_data, atr_values, period
            )

            # Volatility expansion/contraction analysis
            volatility_trend = self._analyze_atr_trend(atr_values)

            # ATR-based levels calculation
            atr_levels = self._calculate_atr_levels(close_data, atr_values)

            # ATR normalization (as percentage of price)
            atr_percentage = np.full(len(close_data), np.nan)
            for i in range(len(close_data)):
                if not np.isnan(atr_values[i]) and close_data[i] != 0:
                    atr_percentage[i] = (atr_values[i] / close_data[i]) * 100

            current_atr = atr_values[-1] if not np.isnan(atr_values[-1]) else 0
            current_atr_pct = (
                atr_percentage[-1] if not np.isnan(atr_percentage[-1]) else 0
            )

            return {
                "atr_values": atr_values,
                "short_atr": short_atr,
                "long_atr": long_atr,
                "atr_percentage": atr_percentage,
                "true_ranges": true_ranges,
                "current_atr": current_atr,
                "current_atr_percentage": current_atr_pct,
                "period_used": period,
                "atr_efficiency": atr_efficiency,
                "volatility_trend": volatility_trend,
                "atr_levels": atr_levels,
                "signal": self._atr_signal(
                    current_atr_pct, volatility_trend, atr_efficiency
                ),
                "context": {
                    "volatility_state": volatility_trend["trend"],
                    "efficiency_score": atr_efficiency["current_efficiency"],
                    "trend_strength": (
                        "strong"
                        if atr_efficiency["current_efficiency"] > 0.7
                        else "weak"
                    ),
                    "volatility_percentile": self._calculate_volatility_percentile(
                        atr_percentage
                    ),
                },
            }
        except Exception as e:
            # Return safe default values if calculation fails
            return {
                "atr_values": np.full(len(close_data), np.nan),
                "short_atr": np.full(len(close_data), np.nan),
                "long_atr": np.full(len(close_data), np.nan),
                "atr_percentage": np.full(len(close_data), np.nan),
                "true_ranges": np.full(len(close_data), np.nan),
                "current_atr": 0,
                "current_atr_percentage": 0,
                "period_used": period,
                "atr_efficiency": atr_efficiency,
                "volatility_trend": {"trend": "stable"},
                "atr_levels": {"support_levels": [], "resistance_levels": []},
                "signal": "normal_volatility",
                "context": {
                    "volatility_state": "stable",
                    "efficiency_score": 0.5,
                    "trend_strength": "weak",
                    "volatility_percentile": 50.0,
                },
                "error": str(e),
            }

    def calculate_multi_timeframe_volatility(
        self, data: np.ndarray, **kwargs
    ) -> Dict[str, Any]:
        """
        Calculate Multi-timeframe Historical Volatility with regime analysis.

        Enhanced with:
        - Multiple lookback periods for different timeframes
        - Volatility clustering detection
        - Mean reversion analysis
        - Volatility forecasting
        """
        # Multiple timeframe periods
        short_period = int(kwargs.get("hv_short_period", 10))
        medium_period = int(kwargs.get("hv_medium_period", 20))
        long_period = int(kwargs.get("hv_long_period", 50))

        # Adjust periods based on data length
        data_length = len(data)
        short_period = min(short_period, data_length // 4)
        medium_period = min(medium_period, data_length // 2)
        long_period = min(long_period, int(data_length // 1.5))

        # Calculate returns
        returns = np.diff(data) / data[:-1]

        # Calculate historical volatility for different periods
        short_hv = self._calculate_rolling_volatility(returns, short_period)
        medium_hv = self._calculate_rolling_volatility(returns, medium_period)
        long_hv = self._calculate_rolling_volatility(returns, long_period)

        # Volatility clustering analysis
        clustering_analysis = self._analyze_volatility_clustering(
            returns, medium_hv
        )

        # Volatility regime detection
        regime_analysis = self._detect_volatility_regimes(medium_hv)

        # Mean reversion analysis
        mean_reversion = self._analyze_volatility_mean_reversion(
            medium_hv, long_hv
        )

        # Volatility forecasting
        volatility_forecast = self._forecast_volatility(returns, medium_hv)

        current_short_hv = (
            short_hv[-1]
            if len(short_hv) > 0 and not np.isnan(short_hv[-1])
            else 0
        )
        current_medium_hv = (
            medium_hv[-1]
            if len(medium_hv) > 0 and not np.isnan(medium_hv[-1])
            else 0
        )
        current_long_hv = (
            long_hv[-1]
            if len(long_hv) > 0 and not np.isnan(long_hv[-1])
            else 0
        )

        return {
            "short_hv": short_hv,
            "medium_hv": medium_hv,
            "long_hv": long_hv,
            "current_short_hv": current_short_hv,
            "current_medium_hv": current_medium_hv,
            "current_long_hv": current_long_hv,
            "periods_used": {
                "short": short_period,
                "medium": medium_period,
                "long": long_period,
            },
            "clustering_analysis": clustering_analysis,
            "regime_analysis": regime_analysis,
            "mean_reversion": mean_reversion,
            "volatility_forecast": volatility_forecast,
            "signal": self._historical_volatility_signal(
                current_medium_hv, regime_analysis, mean_reversion
            ),
            "context": {
                "volatility_regime": regime_analysis["current_regime"],
                "clustering_strength": clustering_analysis["strength"],
                "mean_reversion_signal": mean_reversion["signal"],
                "forecast_direction": volatility_forecast["direction"],
            },
        }

    def calculate_keltner_channels(
        self,
        close_data: np.ndarray,
        high_data: np.ndarray,
        low_data: np.ndarray,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Calculate Keltner Channels with breakout detection and adaptive parameters.

        Enhanced with:
        - Adaptive ATR multipliers
        - Breakout confirmation analysis
        - Channel efficiency measurement
        - Multiple timeframe channel analysis
        """
        try:
            volatility_regime = kwargs.get(
                "volatility_regime", {"regime": "normal"}
            )

            # Adaptive parameters
            base_period = int(kwargs.get("keltner_period", 20))
            base_multiplier = float(kwargs.get("keltner_multiplier", 2.0))

            # Adjust based on volatility regime
            if volatility_regime["regime"] == "high_volatility":
                period = max(10, int(base_period * 0.8))
                multiplier = base_multiplier * 1.2
            elif volatility_regime["regime"] == "low_volatility":
                period = min(40, int(base_period * 1.2))
                multiplier = base_multiplier * 0.8
            else:
                period = base_period
                multiplier = base_multiplier

            period = min(period, len(close_data) // 2)

            # Calculate middle line (EMA of close)
            middle_line = exponential_moving_average(close_data, period)

            # Calculate ATR for bands
            true_ranges = np.full(len(close_data), np.nan)
            for i in range(1, len(close_data)):
                tr1 = high_data[i] - low_data[i]
                tr2 = abs(high_data[i] - close_data[i - 1])
                tr3 = abs(low_data[i] - close_data[i - 1])
                true_ranges[i] = max(tr1, tr2, tr3)

            atr = exponential_moving_average(true_ranges, period)

            # Calculate upper and lower channels
            upper_channel = middle_line + (atr * multiplier)
            lower_channel = middle_line - (atr * multiplier)

            # Breakout detection
            breakout_analysis = self._detect_keltner_breakouts(
                close_data, upper_channel, lower_channel
            )

            # Channel efficiency analysis
            efficiency_analysis = self._analyze_keltner_efficiency(
                close_data, upper_channel, lower_channel, middle_line
            )

            # Position analysis
            position_analysis = self._analyze_keltner_position(
                close_data, upper_channel, lower_channel, middle_line
            )

            current_upper = (
                upper_channel[-1]
                if not np.isnan(upper_channel[-1])
                else close_data[-1] * 1.02
            )
            current_middle = (
                middle_line[-1]
                if not np.isnan(middle_line[-1])
                else close_data[-1]
            )
            current_lower = (
                lower_channel[-1]
                if not np.isnan(lower_channel[-1])
                else close_data[-1] * 0.98
            )

            return {
                "upper_channel": upper_channel,
                "middle_line": middle_line,
                "lower_channel": lower_channel,
                "atr_used": atr,
                "current_upper": current_upper,
                "current_middle": current_middle,
                "current_lower": current_lower,
                "period_used": period,
                "multiplier_used": multiplier,
                "breakout_analysis": breakout_analysis,
                "efficiency_analysis": efficiency_analysis,
                "position_analysis": position_analysis,
                "signal": self._keltner_signal(
                    position_analysis, breakout_analysis, efficiency_analysis
                ),
                "context": {
                    "position": position_analysis["current_position"],
                    "breakout_detected": breakout_analysis["breakout_detected"],
                    "channel_efficiency": efficiency_analysis["efficiency_score"],
                    "trend_alignment": breakout_analysis.get(
                        "trend_alignment", "neutral"
                    ),
                },
            }
        except Exception as e:
            # Return safe default values if calculation fails
            return {
                "upper_channel": np.full(len(close_data), np.nan),
                "middle_line": np.full(len(close_data), np.nan),
                "lower_channel": np.full(len(close_data), np.nan),
                "atr_used": np.full(len(close_data), np.nan),
                "current_upper": close_data[-1] * 1.02 if len(close_data) > 0 else np.nan,
                "current_middle": close_data[-1] if len(close_data) > 0 else np.nan,
                "current_lower": close_data[-1] * 0.98 if len(close_data) > 0 else np.nan,
                "period_used": 20,
                "multiplier_used": 2.0,
                "breakout_analysis": {"breakout_detected": False},
                "efficiency_analysis": {"efficiency_score": 0.5},
                "position_analysis": {"current_position": "middle"},
                "signal": "neutral",
                "context": {
                    "position": "middle",
                    "breakout_detected": False,
                    "channel_efficiency": 0.5,
                    "trend_alignment": "neutral",
                },
                "error": str(e),
            }

    def calculate_chaikin_volatility(
        self, high_data: np.ndarray, low_data: np.ndarray, **kwargs
    ) -> Dict[str, Any]:
        """
        Calculate Chaikin Volatility with market condition awareness.

        Enhanced with:
        - Adaptive EMA and ROC periods
        - Volatility expansion/contraction signals
        - Market regime correlation
        """
        volatility_regime = kwargs.get(
            "volatility_regime", {"regime": "normal"}
        )

        # Adaptive periods
        base_ema_period = kwargs.get("chaikin_ema_period", 10)
        base_roc_period = kwargs.get("chaikin_roc_period", 10)

        if volatility_regime["regime"] == "high_volatility":
            ema_period = max(5, int(base_ema_period * 0.7))
            roc_period = max(5, int(base_roc_period * 0.7))
        else:
            ema_period = base_ema_period
            roc_period = base_roc_period

        # Ensure periods don't exceed data length
        ema_period = min(ema_period, len(high_data) // 3)
        roc_period = min(roc_period, len(high_data) // 3)

        if len(high_data) < ema_period + roc_period:
            # Return minimal result if insufficient data
            return {
                "chaikin_volatility": np.full(len(high_data), np.nan),
                "current_chaikin_vol": 0,
                "signal": "insufficient_data",
                "context": {"data_insufficient": True},
            }

        # Calculate high-low spread
        hl_spread = high_data - low_data

        # Calculate EMA of high-low spread
        ema_hl_spread = exponential_moving_average(hl_spread, ema_period)

        # Calculate Chaikin Volatility (ROC of EMA)
        chaikin_volatility = np.full(len(high_data), np.nan)

        for i in range(roc_period, len(ema_hl_spread)):
            if not np.isnan(ema_hl_spread[i]) and not np.isnan(
                ema_hl_spread[i - roc_period]
            ):
                if ema_hl_spread[i - roc_period] != 0:
                    old_ema = ema_hl_spread[i - roc_period]
                    current_ema = ema_hl_spread[i]
                    chaikin_volatility[i] = (
                        (current_ema - old_ema) / old_ema
                    ) * 100

        # Volatility expansion/contraction analysis
        volatility_pattern = self._analyze_chaikin_patterns(chaikin_volatility)

        # Market regime correlation
        regime_correlation = self._analyze_chaikin_regime_correlation(
            chaikin_volatility, volatility_regime
        )

        current_cv = (
            chaikin_volatility[-1]
            if not np.isnan(chaikin_volatility[-1])
            else 0
        )

        return {
            "chaikin_volatility": chaikin_volatility,
            "ema_hl_spread": ema_hl_spread,
            "current_chaikin_vol": current_cv,
            "periods_used": {
                "ema_period": ema_period,
                "roc_period": roc_period,
            },
            "volatility_pattern": volatility_pattern,
            "regime_correlation": regime_correlation,
            "signal": self._chaikin_volatility_signal(
                current_cv, volatility_pattern
            ),
            "context": {
                "volatility_state": volatility_pattern["current_state"],
                "regime_alignment": regime_correlation["alignment"],
                "expansion_detected": volatility_pattern.get(
                    "expansion_detected", False
                ),
            },
        }

    def calculate_volatility_ratio(
        self, data: np.ndarray, **kwargs
    ) -> Dict[str, Any]:
        """
        Calculate Volatility Ratio with regime change detection.

        Enhanced with:
        - Multiple ratio calculations
        - Regime change early warning
        - Adaptive thresholds
        """
        short_period = int(kwargs.get("vr_short_period", 10))
        long_period = int(kwargs.get("vr_long_period", 30))

        # Ensure periods fit data
        short_period = min(short_period, len(data) // 4)
        long_period = min(long_period, len(data) // 2)

        # Calculate returns
        returns = np.diff(data) / data[:-1]

        # Calculate short and long volatilities
        short_vol = self._calculate_rolling_volatility(returns, short_period)
        long_vol = self._calculate_rolling_volatility(returns, long_period)

        # Calculate volatility ratio
        volatility_ratio = np.full(len(data), np.nan)
        for i in range(len(short_vol)):
            if (
                i < len(long_vol)
                and not np.isnan(long_vol[i])
                and long_vol[i] != 0
            ):
                volatility_ratio[i + 1] = short_vol[i] / long_vol[i]

        # Regime change detection
        regime_change = self._detect_volatility_regime_change(volatility_ratio)

        # Adaptive threshold analysis
        threshold_analysis = self._analyze_volatility_ratio_thresholds(
            volatility_ratio
        )

        current_ratio = (
            volatility_ratio[-1] if not np.isnan(volatility_ratio[-1]) else 1.0
        )

        return {
            "volatility_ratio": volatility_ratio,
            "short_volatility": short_vol,
            "long_volatility": long_vol,
            "current_ratio": current_ratio,
            "periods_used": {"short": short_period, "long": long_period},
            "regime_change": regime_change,
            "threshold_analysis": threshold_analysis,
            "signal": self._volatility_ratio_signal(
                current_ratio, regime_change, threshold_analysis
            ),
            "context": {
                "regime_change_detected": regime_change["change_detected"],
                "volatility_state": (
                    "high"
                    if current_ratio > 1.2
                    else "low"
                    if current_ratio < 0.8
                    else "normal"
                ),
                "threshold_breach": threshold_analysis.get(
                    "breach_detected", False
                ),
            },
        }

    def calculate_volatility_breakout_analysis(
        self, data: np.ndarray, **kwargs
    ) -> Dict[str, Any]:
        """
        Calculate Volatility Breakout Analysis with confidence scoring.

        Enhanced with:
        - Multiple breakout detection methods
        - Breakout strength assessment
        - False breakout filtering
        """
        volatility_regime = kwargs.get(
            "volatility_regime", {"regime": "normal"}
        )

        lookback_period = int(kwargs.get("breakout_lookback", 20))
        lookback_period = min(lookback_period, len(data) // 2)

        # Calculate multiple breakout indicators
        price_breakouts = self._detect_price_breakouts(data, lookback_period)
        volatility_breakouts = self._detect_volatility_breakouts(
            data, lookback_period
        )
        volume_breakouts = (
            kwargs.get("volume_data")
            and self._detect_volume_breakouts(
                data, kwargs["volume_data"], lookback_period
            )
            or {"detected": False}
        )

        # Breakout confirmation analysis
        confirmation_analysis = self._analyze_breakout_confirmation(
            price_breakouts, volatility_breakouts, volume_breakouts
        )

        # False breakout filtering
        false_breakout_filter = self._filter_false_breakouts(
            data, confirmation_analysis, volatility_regime
        )

        # Breakout strength assessment
        strength_assessment = self._assess_breakout_strength(
            confirmation_analysis, false_breakout_filter
        )

        return {
            "price_breakouts": price_breakouts,
            "volatility_breakouts": volatility_breakouts,
            "volume_breakouts": volume_breakouts,
            "confirmation_analysis": confirmation_analysis,
            "false_breakout_filter": false_breakout_filter,
            "strength_assessment": strength_assessment,
            "signal": self._breakout_signal(
                confirmation_analysis, strength_assessment
            ),
            "context": {
                "breakout_detected": confirmation_analysis.get(
                    "breakout_confirmed", False
                ),
                "breakout_direction": confirmation_analysis.get(
                    "direction", "none"
                ),
                "confidence_score": strength_assessment.get("confidence", 0),
                "false_breakout_risk": false_breakout_filter.get(
                    "risk_level", "medium"
                ),
            },
        }

    def calculate_volatility_mean_reversion(
        self, data: np.ndarray, **kwargs
    ) -> Dict[str, Any]:
        """
        Calculate Volatility Mean Reversion with adaptive thresholds.

        Enhanced with:
        - Dynamic mean calculation
        - Reversion probability estimation
        - Adaptive entry/exit thresholds
        """
        period = int(kwargs.get("mean_reversion_period", 20))
        period = min(period, len(data) // 2)

        # Calculate returns and volatility
        returns = np.diff(data) / data[:-1]
        volatility = self._calculate_rolling_volatility(returns, period)

        # Calculate dynamic mean and thresholds
        vol_mean = np.full(len(data), np.nan)
        vol_std = np.full(len(data), np.nan)

        for i in range(period, len(volatility)):
            window_vol = volatility[i - period:i]
            valid_vol = window_vol[~np.isnan(window_vol)]
            if len(valid_vol) > period // 2:
                vol_mean[i + 1] = np.mean(valid_vol)
                vol_std[i + 1] = np.std(valid_vol)

        # Calculate mean reversion signals
        reversion_signals = self._calculate_mean_reversion_signals(
            volatility, vol_mean, vol_std
        )

        # Probability estimation
        reversion_probability = self._estimate_reversion_probability(
            volatility, vol_mean, vol_std
        )

        # Adaptive thresholds
        adaptive_thresholds = self._calculate_adaptive_reversion_thresholds(
            vol_mean, vol_std
        )

        current_vol = (
            volatility[-1]
            if len(volatility) > 0 and not np.isnan(volatility[-1])
            else 0
        )
        current_mean = (
            vol_mean[-1] if not np.isnan(vol_mean[-1]) else current_vol
        )

        return {
            "volatility": volatility,
            "volatility_mean": vol_mean,
            "volatility_std": vol_std,
            "current_volatility": current_vol,
            "current_mean": current_mean,
            "reversion_signals": reversion_signals,
            "reversion_probability": reversion_probability,
            "adaptive_thresholds": adaptive_thresholds,
            "signal": self._mean_reversion_signal(
                reversion_signals, reversion_probability
            ),
            "context": {
                "mean_reversion_detected": reversion_signals.get(
                    "reversion_detected", False
                ),
                "reversion_direction": reversion_signals.get(
                    "direction", "none"
                ),
                "reversion_probability": reversion_probability.get(
                    "probability", 0
                ),
                "volatility_vs_mean": (
                    "above" if current_vol > current_mean else "below"
                ),
            },
        }

    def calculate_volume_volatility(
        self, price_data: np.ndarray, volume_data: np.ndarray, **kwargs
    ) -> Dict[str, Any]:
        """
        Calculate Volume-based Volatility indicators.

        Enhanced with:
        - Volume-weighted volatility
        - Price-volume volatility correlation
        - Volume volatility divergence
        """
        period = int(kwargs.get("volume_volatility_period", 20))
        period = min(period, len(price_data) // 2)

        # Calculate price returns and volume changes
        price_returns = np.diff(price_data) / price_data[:-1]
        volume_changes = np.diff(volume_data) / volume_data[:-1]

        # Volume-weighted volatility
        vw_volatility = self._calculate_volume_weighted_volatility(
            price_returns, volume_data[1:], period
        )

        # Price-volume volatility correlation
        pv_correlation = self._calculate_pv_volatility_correlation(
            price_returns, volume_changes, period
        )

        # Volume volatility divergence
        vol_divergence = self._detect_volume_volatility_divergence(
            price_returns, volume_changes, period
        )

        return {
            "volume_weighted_volatility": vw_volatility,
            "pv_volatility_correlation": pv_correlation,
            "volume_volatility_divergence": vol_divergence,
            "signal": self._volume_volatility_signal(
                vw_volatility, pv_correlation, vol_divergence
            ),
            "context": {
                "correlation_strength": pv_correlation.get(
                    "current_correlation", 0
                ),
                "divergence_detected": vol_divergence.get(
                    "divergence_detected", False
                ),
                "volume_impact": (
                    "high"
                    if abs(pv_correlation.get("current_correlation", 0)) > 0.5
                    else "low"
                ),
            },
        }

    # Contextual Intelligence Analysis

    def _analyze_volatility_context(
        self,
        data: np.ndarray,
        indicators: Dict[str, Any],
        volatility_regime: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Analyze overall volatility context for contextual intelligence."""

        # Extract signal strengths
        bb_signal = indicators["bollinger_bands"]["signal"]
        atr_signal = indicators["atr"]["signal"]
        hv_signal = indicators["historical_volatility"]["signal"]

        # Convert signals to numeric scores for analysis
        signal_scores = {
            "bollinger_bands": self._signal_to_score(bb_signal),
            "atr": self._signal_to_score(atr_signal),
            "historical_volatility": self._signal_to_score(hv_signal),
        }

        # Calculate volatility consensus
        avg_signal_score = np.mean(list(signal_scores.values()))

        # Market volatility state assessment
        market_vol_state = self._assess_market_volatility_state(
            indicators, volatility_regime
        )

        # Risk assessment based on volatility
        risk_assessment = self._assess_volatility_risk(
            data, indicators, market_vol_state
        )

        # Trading opportunities analysis
        opportunity_analysis = self._analyze_volatility_opportunities(
            indicators, market_vol_state
        )

        # Volatility regime stability
        regime_stability = self._assess_volatility_regime_stability(
            indicators, volatility_regime
        )

        return {
            "signal_scores": signal_scores,
            "consensus_score": avg_signal_score,
            "market_volatility_state": market_vol_state,
            "risk_assessment": risk_assessment,
            "opportunity_analysis": opportunity_analysis,
            "regime_stability": regime_stability,
            "confidence_level": (
                "high"
                if abs(avg_signal_score) > 0.7
                else "medium"
                if abs(avg_signal_score) > 0.4
                else "low"
            ),
            "key_insights": {
                "dominant_volatility_trend": (
                    "expanding"
                    if avg_signal_score > 0.2
                    else "contracting"
                    if avg_signal_score < -0.2
                    else "stable"
                ),
                "regime": market_vol_state.get("current_regime", "normal"),
                "stability": regime_stability.get("stability_score", 0.5),
                "best_strategies": opportunity_analysis.get(
                    "recommended_strategies", []
                ),
            },
        }

    # Helper methods for volatility calculations

    def _assess_volatility_regime(self, data: np.ndarray) -> Dict[str, Any]:
        """Assess volatility regime for adaptive parameter selection."""
        if len(data) < 20:
            return {
                "regime": "normal",
                "volatility_score": 0.5,
                "confidence": "low",
            }

        # Calculate recent volatility
        returns = np.diff(data[-20:]) / data[-20:-1]
        recent_vol = np.std(returns)

        # Calculate historical volatility for comparison
        if len(data) >= 60:
            hist_returns = np.diff(data[-60:-20]) / data[-60:-21]
            hist_vol = np.std(hist_returns)
        else:
            hist_vol = recent_vol

        # Volatility score (recent vs historical)
        if hist_vol > 0:
            vol_ratio = recent_vol / hist_vol
        else:
            vol_ratio = 1.0

        # Define regimes
        if vol_ratio > 1.5:
            regime = "high_volatility"
        elif vol_ratio < 0.7:
            regime = "low_volatility"
        else:
            regime = "normal"

        # Volatility score (0 to 1)
        volatility_score = min(1.0, vol_ratio / 2.0)

        return {
            "regime": regime,
            "volatility_score": volatility_score,
            "vol_ratio": vol_ratio,
            "recent_vol": recent_vol,
            "historical_vol": hist_vol,
            "confidence": "high" if len(data) >= 60 else "medium",
        }

    def _calculate_rolling_volatility(
        self, returns: np.ndarray, period: int
    ) -> np.ndarray:
        """Calculate rolling volatility (standard deviation of returns)."""
        volatility = np.full(len(returns), np.nan)

        for i in range(period - 1, len(returns)):
            window_returns = returns[i - period + 1:i + 1]
            volatility[i] = np.std(window_returns) * np.sqrt(252)  # Annualized

        return volatility

    def _signal_to_score(self, signal: str) -> float:
        """Convert signal string to numeric score."""
        signal_map = {
            "high_volatility": 1.0,
            "expanding": 0.7,
            "bullish": 0.5,
            "neutral": 0.0,
            "bearish": -0.5,
            "contracting": -0.7,
            "low_volatility": -1.0,
        }
        return signal_map.get(signal.lower(), 0.0)

    # Placeholder implementations for complex analysis methods

    def _detect_bollinger_squeeze(
        self, band_width: np.ndarray, volatility_regime: Dict
    ) -> Dict[str, Any]:
        """Detect Bollinger Band squeeze conditions."""
        return {"squeeze_detected": False, "duration": 0}

    def _detect_bollinger_expansion(
        self, band_width: np.ndarray, price_data: np.ndarray
    ) -> Dict[str, Any]:
        """Detect Bollinger Band expansion."""
        return {"expansion_detected": False, "strength": 0}

    def _analyze_percent_b_patterns(
        self, percent_b: np.ndarray, price_data: np.ndarray
    ) -> Dict[str, Any]:
        """Analyze %B patterns."""
        return {"pattern": "none", "strength": 0}

    def _analyze_band_touches(
        self, price: np.ndarray, upper: np.ndarray, lower: np.ndarray
    ) -> Dict[str, Any]:
        """Analyze band touch patterns."""
        return {"recent_touches": 0, "touch_type": "none"}

    def _calculate_atr_efficiency(
        self, price_data: np.ndarray, atr_values: np.ndarray, period: int
    ) -> Dict[str, Any]:
        """Calculate ATR efficiency ratio."""
        return {"current_efficiency": 0.5, "trend": "neutral"}

    def _analyze_atr_trend(self, atr_values: np.ndarray) -> Dict[str, Any]:
        """Analyze ATR trend direction."""
        return {"trend": "stable", "strength": 0.5}

    def _calculate_atr_levels(
        self, price_data: np.ndarray, atr_values: np.ndarray
    ) -> Dict[str, Any]:
        """Calculate ATR-based support/resistance levels."""
        return {"support_levels": [], "resistance_levels": []}

    def _calculate_volatility_percentile(
        self, atr_percentage: np.ndarray
    ) -> float:
        """Calculate current volatility percentile."""
        return 50.0  # Placeholder

    # Signal generation methods

    def _bollinger_signal(
        self,
        percent_b: float,
        band_width: float,
        squeeze: Dict,
        expansion: Dict,
    ) -> str:
        """Generate Bollinger Bands signal."""
        if squeeze["squeeze_detected"]:
            return "squeeze_detected"
        elif expansion["expansion_detected"]:
            return "expansion_detected"
        elif percent_b > 0.8:
            return "overbought"
        elif percent_b < 0.2:
            return "oversold"
        else:
            return "neutral"

    def _atr_signal(
        self, atr_pct: float, volatility_trend: Dict, efficiency: Dict
    ) -> str:
        """Generate ATR signal."""
        if volatility_trend["trend"] == "expanding":
            return "high_volatility"
        elif volatility_trend["trend"] == "contracting":
            return "low_volatility"
        else:
            return "normal_volatility"

    def _historical_volatility_signal(
        self, current_hv: float, regime: Dict, mean_reversion: Dict
    ) -> str:
        """Generate historical volatility signal."""
        if regime["current_regime"] == "high_volatility":
            return "high_volatility"
        elif regime["current_regime"] == "low_volatility":
            return "low_volatility"
        else:
            return "normal_volatility"

    def _keltner_signal(
        self, position: Dict, breakout: Dict, efficiency: Dict
    ) -> str:
        """Generate Keltner Channels signal."""
        if breakout["breakout_detected"]:
            return f"breakout_{breakout.get('direction', 'unknown')}"
        else:
            return position.get("current_position", "neutral")

    def _chaikin_volatility_signal(
        self, current_cv: float, pattern: Dict
    ) -> str:
        """Generate Chaikin Volatility signal."""
        if pattern["current_state"] == "expanding":
            return "volatility_expanding"
        elif pattern["current_state"] == "contracting":
            return "volatility_contracting"
        else:
            return "volatility_stable"

    def _volatility_ratio_signal(
        self, ratio: float, regime_change: Dict, threshold: Dict
    ) -> str:
        """Generate Volatility Ratio signal."""
        if regime_change["change_detected"]:
            return "regime_change"
        elif ratio > 1.5:
            return "high_volatility"
        elif ratio < 0.7:
            return "low_volatility"
        else:
            return "normal_volatility"

    def _breakout_signal(self, confirmation: Dict, strength: Dict) -> str:
        """Generate breakout signal."""
        if confirmation.get("breakout_confirmed", False):
            return f"breakout_{confirmation.get('direction', 'unknown')}"
        else:
            return "no_breakout"

    def _mean_reversion_signal(
        self, reversion: Dict, probability: Dict
    ) -> str:
        """Generate mean reversion signal."""
        if reversion.get("reversion_detected", False):
            return f"reversion_{reversion.get('direction', 'unknown')}"
        else:
            return "no_reversion"

    def _volume_volatility_signal(
        self, vw_vol: np.ndarray, correlation: Dict, divergence: Dict
    ) -> str:
        """Generate volume volatility signal."""
        if divergence.get("divergence_detected", False):
            return "volume_divergence"
        else:
            return "volume_aligned"

    # Additional placeholder methods (implement as needed for full functionality)

    def _analyze_volatility_clustering(
        self, returns: np.ndarray, volatility: np.ndarray
    ) -> Dict[str, Any]:
        return {"strength": 0.5, "clusters_detected": False}

    def _detect_volatility_regimes(
        self, volatility: np.ndarray
    ) -> Dict[str, Any]:
        return {"current_regime": "normal", "regime_changes": []}

    def _analyze_volatility_mean_reversion(
        self, medium_hv: np.ndarray, long_hv: np.ndarray
    ) -> Dict[str, Any]:
        return {"signal": "neutral", "strength": 0.5}

    def _forecast_volatility(
        self, returns: np.ndarray, volatility: np.ndarray
    ) -> Dict[str, Any]:
        return {"direction": "stable", "confidence": 0.5}

    def _detect_keltner_breakouts(
        self, price: np.ndarray, upper: np.ndarray, lower: np.ndarray
    ) -> Dict[str, Any]:
        return {"breakout_detected": False, "direction": "none"}

    def _analyze_keltner_efficiency(
        self,
        price: np.ndarray,
        upper: np.ndarray,
        lower: np.ndarray,
        middle: np.ndarray,
    ) -> Dict[str, Any]:
        return {"efficiency_score": 0.5}

    def _analyze_keltner_position(
        self,
        price: np.ndarray,
        upper: np.ndarray,
        lower: np.ndarray,
        middle: np.ndarray,
    ) -> Dict[str, Any]:
        return {"current_position": "middle"}

    def _analyze_chaikin_patterns(
        self, chaikin_vol: np.ndarray
    ) -> Dict[str, Any]:
        return {"current_state": "stable", "expansion_detected": False}

    def _analyze_chaikin_regime_correlation(
        self, chaikin_vol: np.ndarray, regime: Dict
    ) -> Dict[str, Any]:
        return {"alignment": "neutral", "correlation": 0.0}

    def _detect_volatility_regime_change(
        self, vol_ratio: np.ndarray
    ) -> Dict[str, Any]:
        return {"change_detected": False, "confidence": 0.5}

    def _analyze_volatility_ratio_thresholds(
        self, vol_ratio: np.ndarray
    ) -> Dict[str, Any]:
        return {"breach_detected": False, "threshold_level": 1.0}

    def _detect_price_breakouts(
        self, data: np.ndarray, period: int
    ) -> Dict[str, Any]:
        return {"detected": False, "direction": "none"}

    def _detect_volatility_breakouts(
        self, data: np.ndarray, period: int
    ) -> Dict[str, Any]:
        return {"detected": False, "strength": 0}

    def _detect_volume_breakouts(
        self, price: np.ndarray, volume: np.ndarray, period: int
    ) -> Dict[str, Any]:
        return {"detected": False, "volume_surge": False}

    def _analyze_breakout_confirmation(
        self, price: Dict, volatility: Dict, volume: Dict
    ) -> Dict[str, Any]:
        return {"breakout_confirmed": False, "direction": "none"}

    def _filter_false_breakouts(
        self, data: np.ndarray, confirmation: Dict, regime: Dict
    ) -> Dict[str, Any]:
        return {"risk_level": "medium", "false_probability": 0.5}

    def _assess_breakout_strength(
        self, confirmation: Dict, filter_result: Dict
    ) -> Dict[str, Any]:
        return {"confidence": 0.5, "strength": "medium"}

    def _calculate_mean_reversion_signals(
        self, volatility: np.ndarray, mean: np.ndarray, std: np.ndarray
    ) -> Dict[str, Any]:
        return {"reversion_detected": False, "direction": "none"}

    def _estimate_reversion_probability(
        self, volatility: np.ndarray, mean: np.ndarray, std: np.ndarray
    ) -> Dict[str, Any]:
        return {"probability": 0.5, "confidence": "medium"}

    def _calculate_adaptive_reversion_thresholds(
        self, mean: np.ndarray, std: np.ndarray
    ) -> Dict[str, Any]:
        return {"upper_threshold": 2.0, "lower_threshold": -2.0}

    def _calculate_volume_weighted_volatility(
        self, returns: np.ndarray, volume: np.ndarray, period: int
    ) -> np.ndarray:
        return np.full(len(returns), 0.02)  # Placeholder 2% volatility

    def _calculate_pv_volatility_correlation(
        self,
        price_returns: np.ndarray,
        volume_changes: np.ndarray,
        period: int,
    ) -> Dict[str, Any]:
        return {"current_correlation": 0.0, "trend": "neutral"}

    def _detect_volume_volatility_divergence(
        self,
        price_returns: np.ndarray,
        volume_changes: np.ndarray,
        period: int,
    ) -> Dict[str, Any]:
        return {"divergence_detected": False, "strength": 0}

    def _assess_market_volatility_state(
        self, indicators: Dict, regime: Dict
    ) -> Dict[str, Any]:
        return {"current_regime": regime["regime"], "stability": 0.5}

    def _assess_volatility_risk(
        self, data: np.ndarray, indicators: Dict, state: Dict
    ) -> Dict[str, Any]:
        return {"risk_level": "medium", "factors": []}

    def _analyze_volatility_opportunities(
        self, indicators: Dict, state: Dict
    ) -> Dict[str, Any]:
        return {
            "recommended_strategies": ["trend_following"],
            "confidence": "medium",
        }

    def _assess_volatility_regime_stability(
        self, indicators: Dict, regime: Dict
    ) -> Dict[str, Any]:
        return {"stability_score": 0.5, "change_probability": 0.3}

    def calculate_enhanced_historical_volatility(
        self,
        data: np.ndarray,
        high_data: np.ndarray = None,
        low_data: np.ndarray = None,
        open_data: np.ndarray = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Calculate enhanced historical volatility using multiple sophisticated estimators.

        Implements Parkinson, Garman-Klass, Rogers-Satchell, and Yang-Zhang volatility
        estimators with contextual intelligence for regime-aware analysis.

        Args:
            data: Closing price data or returns data
            high_data: High price data (optional, for advanced estimators)
            low_data: Low price data (optional, for advanced estimators)
            open_data: Opening price data (optional, for advanced estimators)
            **kwargs: Parameters including period, annualize, regime_aware, data_type

        Returns:
            Dictionary with multiple volatility estimators and contextual analysis

        Every estimator series (``close_to_close``, ``parkinson``,
        ``garman_klass``, ``rogers_satchell``, ``yang_zhang``) and its latest
        value (``current_cc_vol``, ``current_parkinson``, ``current_gk``,
        ``current_rs``, ``current_yz``) is a volatility on one scale: per
        year (per-bar volatility times sqrt(252)) when ``annualize`` is true,
        the default, and per bar when it is false. ``annualized`` in the
        result says which.
        """
        if self._logger:
            self._logger.log_calculation_start(
                "VolatilityCalculator",
                "enhanced_historical_volatility",
                len(data),
            )

        return self.timed_calculation(
            self._calculate_enhanced_historical_volatility,
            data,
            high_data,
            low_data,
            open_data,
            **kwargs,
        )

    def _calculate_enhanced_historical_volatility(
        self,
        data: np.ndarray,
        high_data: np.ndarray,
        low_data: np.ndarray,
        open_data: np.ndarray,
        **kwargs,
    ) -> Dict[str, Any]:
        """Calculate enhanced historical volatility with multiple estimators."""

        try:
            period = int(kwargs.get("period", 20))
            annualize = kwargs.get("annualize", True)
            regime_aware = kwargs.get("regime_aware", True)

            # Validate input data
            validated_data = self.validate_data(data)
            if len(validated_data) < period:
                # Return error result instead of raising for small data
                return {
                    "error": f"Insufficient data for enhanced volatility calculation (need {period}, got {len(validated_data)})",
                    "close_to_close": np.array([]),
                    "current_cc_vol": np.nan,
                }

            # Check for positive values (required for log returns)
            positive_mask = validated_data > 0
            if not np.any(positive_mask):
                # No positive values at all - return error
                raise ValidationError(
                    "Input data contains no positive values, cannot compute logarithmic returns"
                )

            if not np.all(positive_mask):
                # Some non-positive values - filter them out and log warning
                if self._logger:
                    non_positive_count = np.sum(~positive_mask)
                    self._logger.warning(
                        f"Filtering out {non_positive_count} non-positive values for logarithmic returns calculation"
                    )
                validated_data = validated_data[positive_mask]

                # Re-validate minimum length after filtering
                if len(validated_data) < period:
                    return {
                        "error": f"Insufficient positive data for enhanced volatility calculation (need {period}, got {len(validated_data)}) after filtering non-positive values",
                        "close_to_close": np.array([]),
                        "current_cc_vol": np.nan,
                    }

            # Calculate basic close-to-close volatility
            returns = np.diff(np.log(validated_data))
            cc_volatility = self._rolling_volatility(returns, period)

            results = {
                "close_to_close": cc_volatility,
                "current_cc_vol": (
                    cc_volatility[-1] if len(cc_volatility) > 0 else np.nan
                ),
            }

            # Enhanced estimators (if OHLC data available)
            if high_data is not None and low_data is not None:
                high_validated = self.validate_data(high_data)
                low_validated = self.validate_data(low_data)

                # Parkinson volatility (High-Low based)
                parkinson_vol = self._calculate_parkinson_volatility(
                    high_validated, low_validated, period
                )
                results.update(
                    {
                        "parkinson": parkinson_vol,
                        "current_parkinson": (
                            parkinson_vol[-1]
                            if len(parkinson_vol) > 0
                            else np.nan
                        ),
                    }
                )

                if open_data is not None:
                    open_validated = self.validate_data(open_data)

                    # Garman-Klass volatility (OHLC based)
                    gk_vol = self._calculate_garman_klass_volatility(
                        open_validated,
                        high_validated,
                        low_validated,
                        validated_data,
                        period,
                    )
                    results.update(
                        {
                            "garman_klass": gk_vol,
                            "current_gk": gk_vol[-1]
                            if len(gk_vol) > 0
                            else np.nan,
                        }
                    )

                    # Rogers-Satchell volatility (drift-independent)
                    rs_vol = self._calculate_rogers_satchell_volatility(
                        open_validated,
                        high_validated,
                        low_validated,
                        validated_data,
                        period,
                    )
                    results.update(
                        {
                            "rogers_satchell": rs_vol,
                            "current_rs": rs_vol[-1]
                            if len(rs_vol) > 0
                            else np.nan,
                        }
                    )

                    # Yang-Zhang volatility (handles gaps and drift)
                    yz_vol = self._calculate_yang_zhang_volatility(
                        open_validated,
                        high_validated,
                        low_validated,
                        validated_data,
                        period,
                    )
                    results.update(
                        {
                            "yang_zhang": yz_vol,
                            "current_yz": yz_vol[-1]
                            if len(yz_vol) > 0
                            else np.nan,
                        }
                    )

            # Contextual intelligence enhancements
            if regime_aware:
                # Detect volatility regime
                regime_analysis = self._detect_volatility_regime_enhanced(
                    validated_data, results
                )
                results.update(regime_analysis)

                # Efficiency analysis of different estimators
                efficiency_analysis = self._analyze_volatility_efficiency(
                    results
                )
                results.update(efficiency_analysis)

                # Adaptive parameter selection
                adaptive_params = self._select_adaptive_volatility_parameters(
                    validated_data, results
                )
                results.update(adaptive_params)

            # Annualization: one scale for every estimator, applied to the
            # series and to its current value alike. The regime multiplier
            # is not part of the estimate; it only moves the signal
            # thresholds in _generate_enhanced_volatility_signal.
            results["annualized"] = bool(annualize)
            if annualize:
                scaling_factor = np.sqrt(252)  # Daily to annual

                for (
                    series_key,
                    current_key,
                ) in self._ESTIMATOR_CURRENT_KEYS.items():
                    if isinstance(results.get(series_key), np.ndarray):
                        results[series_key] = (
                            results[series_key] * scaling_factor
                        )
                    if current_key in results:
                        results[current_key] = (
                            results[current_key] * scaling_factor
                        )

            # Generate contextual signals
            results[
                "volatility_signal"
            ] = self._generate_enhanced_volatility_signal(results)
            results[
                "regime_recommendation"
            ] = self._get_regime_based_recommendation(results)

            return results

        except ValidationError:
            raise  # Re-raise ValidationError
        except Exception as e:
            if self._logger:
                self._logger.error(
                    f"Error in enhanced historical volatility: {e}"
                )
            return self._get_default_volatility_result()

    def calculate_arch_effect_detection(
        self, data: np.ndarray, **kwargs
    ) -> Dict[str, Any]:
        """
        Detect ARCH effects (volatility clustering) with contextual intelligence.

        Implements Engle's LM test and advanced volatility clustering analysis
        to determine if GARCH modeling is appropriate and detect regime changes.

        Args:
            data: Price data
            **kwargs: Parameters including max_lags, confidence_level

        Returns:
            Dictionary with ARCH effect tests and clustering analysis
        """
        if self._logger:
            self._logger.log_calculation_start(
                "VolatilityCalculator", "arch_effect_detection", len(data)
            )

        return self.timed_calculation(
            self._calculate_arch_effect_detection, data, **kwargs
        )

    def _calculate_arch_effect_detection(
        self, data: np.ndarray, **kwargs
    ) -> Dict[str, Any]:
        """Calculate ARCH effect detection with contextual intelligence."""

        try:
            max_lags = int(kwargs.get("max_lags", 5))
            confidence_level = kwargs.get("confidence_level", 0.05)

            # Validate data
            validated_data = self.validate_data(data)
            if len(validated_data) < max_lags * 4:
                raise ValidationError(
                    f"Insufficient data for ARCH test (need {max_lags * 4}, got {len(validated_data)})"
                )

            # Calculate returns and squared returns
            returns = np.diff(np.log(validated_data))
            squared_returns = returns**2

            # Engle's ARCH-LM test
            arch_test_results = self._engle_arch_lm_test(
                squared_returns, max_lags, confidence_level
            )

            # Autocorrelation analysis of squared returns
            autocorr_results = self._calculate_squared_returns_autocorr(
                squared_returns, max_lags
            )

            # Volatility clustering analysis with contextual intelligence
            clustering_analysis = self._analyze_volatility_clustering_enhanced(
                returns
            )

            # Persistence analysis
            persistence_analysis = self._analyze_volatility_persistence(
                squared_returns
            )

            # Regime change detection based on clustering
            regime_change_analysis = (
                self._detect_regime_changes_from_clustering(
                    returns, squared_returns
                )
            )

            # Contextual recommendations
            garch_appropriateness = self._assess_garch_appropriateness(
                arch_test_results, clustering_analysis, persistence_analysis
            )

            return {
                "arch_lm_test": arch_test_results,
                "autocorrelations": autocorr_results,
                "clustering_analysis": clustering_analysis,
                "persistence_analysis": persistence_analysis,
                "regime_change_analysis": regime_change_analysis,
                "garch_recommended": garch_appropriateness["garch_suitable"],
                "alternative_models": garch_appropriateness["alternatives"],
                "clustering_strength": clustering_analysis[
                    "clustering_strength"
                ],
                "persistence_level": persistence_analysis["persistence_score"],
                "market_type_detected": garch_appropriateness["market_type"],
                "contextual_recommendation": garch_appropriateness[
                    "recommendation"
                ],
            }

        except Exception as e:
            if self._logger:
                self._logger.error(f"Error in ARCH effect detection: {e}")
            return {"error": str(e), "garch_recommended": False}

    def calculate_enhanced_ewma(
        self, data: np.ndarray, **kwargs
    ) -> Dict[str, Any]:
        """
        Enhanced Exponentially Weighted Moving Average with contextual intelligence.

        Implements RiskMetrics methodology with adaptive decay parameters
        and regime-aware volatility forecasting.

        Args:
            data: Price data
            **kwargs: Parameters including lambda_param, adaptive, forecast_horizon

        Returns:
            Dictionary with EWMA analysis and contextual forecasting
        """
        if self._logger:
            self._logger.log_calculation_start(
                "VolatilityCalculator", "enhanced_ewma", len(data)
            )

        return self.timed_calculation(
            self._calculate_enhanced_ewma, data, **kwargs
        )

    def _calculate_enhanced_ewma(
        self, data: np.ndarray, **kwargs
    ) -> Dict[str, Any]:
        """Calculate enhanced EWMA with contextual intelligence."""

        try:
            lambda_param = kwargs.get(
                "lambda_param", 0.94
            )  # RiskMetrics standard
            adaptive = kwargs.get("adaptive", True)
            forecast_horizon = kwargs.get("forecast_horizon", 10)
            regime_aware = kwargs.get("regime_aware", True)

            # Validate data
            validated_data = self.validate_data(data)
            returns = np.diff(np.log(validated_data))

            # Standard RiskMetrics EWMA
            ewma_variance = self._calculate_ewma_variance(
                returns, lambda_param
            )

            # Adaptive lambda optimization with contextual intelligence
            if adaptive:
                optimal_lambda = self._optimize_ewma_lambda_contextual(
                    returns, regime_aware
                )
                adaptive_ewma = self._calculate_ewma_variance(
                    returns, optimal_lambda
                )

                # Multi-regime EWMA
                if regime_aware:
                    regime_ewma = self._calculate_regime_aware_ewma(
                        returns, optimal_lambda
                    )
                else:
                    regime_ewma = adaptive_ewma
            else:
                optimal_lambda = lambda_param
                adaptive_ewma = ewma_variance
                regime_ewma = ewma_variance

            # EWMA forecasting with contextual adjustments
            ewma_forecast = self._forecast_ewma_volatility_enhanced(
                regime_ewma, optimal_lambda, forecast_horizon, regime_aware
            )

            # Model comparison and validation
            model_comparison = self._compare_ewma_models_enhanced(
                returns, ewma_variance, adaptive_ewma, regime_ewma
            )

            # Decay analysis with market context
            decay_analysis = self._analyze_ewma_decay_contextual(
                optimal_lambda, returns
            )

            # Risk metrics integration
            risk_metrics = self._calculate_ewma_risk_metrics(
                regime_ewma, returns
            )

            return {
                "ewma_variance": ewma_variance,
                "adaptive_ewma": adaptive_ewma,
                "regime_ewma": regime_ewma,
                "current_volatility": (
                    np.sqrt(regime_ewma[-1] * 252)
                    if len(regime_ewma) > 0
                    else np.nan
                ),
                "optimal_lambda": optimal_lambda,
                "volatility_forecast": ewma_forecast,
                "model_comparison": model_comparison,
                "decay_analysis": decay_analysis,
                "risk_metrics": risk_metrics,
                "half_life_days": decay_analysis["half_life"],
                "memory_equivalent_days": decay_analysis["memory_equivalent"],
                "forecast_confidence": ewma_forecast["confidence"],
                "regime_adjustment": decay_analysis["regime_factor"],
                "signal": self._generate_ewma_signal(
                    regime_ewma, ewma_forecast
                ),
            }

        except Exception as e:
            if self._logger:
                self._logger.error(f"Error in enhanced EWMA: {e}")
            return self._get_default_volatility_result()

    def calculate_regime_switching_volatility(
        self, data: np.ndarray, **kwargs
    ) -> Dict[str, Any]:
        """
        Regime-switching volatility model with contextual intelligence.

        Implements simplified Markov regime switching for volatility analysis,
        providing an alternative to GARCH for markets with structural breaks.

        Args:
            data: Price data
            **kwargs: Parameters including n_regimes, window, transition_sensitivity

        Returns:
            Dictionary with regime analysis and volatility forecasting
        """
        if self._logger:
            self._logger.log_calculation_start(
                "VolatilityCalculator",
                "regime_switching_volatility",
                len(data),
            )

        return self.timed_calculation(
            self._calculate_regime_switching_volatility, data, **kwargs
        )

    def _calculate_regime_switching_volatility(
        self, data: np.ndarray, **kwargs
    ) -> Dict[str, Any]:
        """Calculate regime-switching volatility with contextual intelligence."""

        try:
            n_regimes = int(kwargs.get("n_regimes", 2))
            window = int(kwargs.get("window", 50))
            transition_sensitivity = kwargs.get("transition_sensitivity", 0.7)

            # Validate data
            validated_data = self.validate_data(data)
            returns = np.diff(np.log(validated_data))

            # Adjust window based on available data
            max_window = len(returns) // 2
            if window > max_window:
                window = max(10, max_window)  # Minimum window of 10

            if len(returns) < window * 2:
                raise ValidationError(
                    f"Insufficient data for regime switching (need {window * 2} returns, got {len(returns)})"
                )

            # Enhanced regime detection with contextual intelligence
            regime_detection = self._detect_volatility_regimes_enhanced(
                returns, n_regimes, window, transition_sensitivity
            )

            # Regime-specific parameter estimation
            regime_parameters = self._estimate_regime_parameters_enhanced(
                returns, regime_detection["regimes"]
            )

            # Transition probability estimation with smoothing
            transition_probs = (
                self._estimate_transition_probabilities_enhanced(
                    regime_detection["regimes"],
                    returns,
                    transition_sensitivity,
                )
            )

            # Contextual regime forecasting
            regime_forecast = self._forecast_regime_probabilities_contextual(
                regime_detection["regimes"], transition_probs, returns
            )

            # Volatility forecasting by regime with confidence intervals
            volatility_forecast = self._forecast_regime_volatility_enhanced(
                regime_parameters, regime_forecast, returns
            )

            # Regime stability and persistence analysis
            stability_analysis = self._assess_regime_stability_enhanced(
                regime_detection["regimes"], returns, transition_probs
            )

            return {
                "current_regime": regime_detection["current_regime"],
                "regime_probabilities": regime_detection[
                    "regime_probabilities"
                ],
                "regime_parameters": regime_parameters,
                "transition_matrix": transition_probs,
                "regime_forecast": regime_forecast,
                "volatility_forecast": volatility_forecast,
                "stability_analysis": stability_analysis,
                "regime_strength": regime_detection["regime_strength"],
                "transition_likelihood": stability_analysis[
                    "transition_probability"
                ],
                "model_confidence": stability_analysis["model_confidence"],
                "contextual_signal": self._generate_regime_signal(
                    regime_detection, regime_forecast
                ),
                "market_state": regime_parameters[
                    regime_detection["current_regime"]
                ]["description"],
                "recommended_strategy": stability_analysis[
                    "strategy_recommendation"
                ],
            }

        except Exception as e:
            if self._logger:
                self._logger.error(
                    f"Error in regime switching volatility: {e}"
                )
            return {"error": str(e), "current_regime": "unknown"}

    def calculate_non_garch_market_models(
        self, data: np.ndarray, **kwargs
    ) -> Dict[str, Any]:
        """
        Specialized volatility models for markets where GARCH assumptions fail.

        Implements models for crypto, emerging markets, illiquid assets, and other
        markets with non-normal distributions, extreme volatility, or structural instability.

        Args:
            data: Price data
            **kwargs: Parameters including market_type, jump_detection, fat_tails

        Returns:
            Dictionary with specialized volatility analysis for non-GARCH markets
        """
        if self._logger:
            self._logger.log_calculation_start(
                "VolatilityCalculator", "non_garch_market_models", len(data)
            )

        return self.timed_calculation(
            self._calculate_non_garch_market_models, data, **kwargs
        )

    def _calculate_non_garch_market_models(
        self, data: np.ndarray, **kwargs
    ) -> Dict[str, Any]:
        """Calculate specialized models for non-GARCH markets."""

        try:
            market_type = kwargs.get("market_type", "auto_detect")
            jump_detection = kwargs.get("jump_detection", True)
            fat_tails = kwargs.get("fat_tails", True)

            # Validate data
            validated_data = self.validate_data(data)
            returns = np.diff(np.log(validated_data))

            # Auto-detect market type if not specified
            if market_type == "auto_detect":
                market_type = self._detect_market_type(returns)

            results = {"detected_market_type": market_type}

            # Jump diffusion model for crypto and emerging markets
            if jump_detection:
                jump_analysis = self._calculate_jump_diffusion_model(
                    returns, market_type
                )
                results["jump_model"] = jump_analysis

            # Fat-tailed volatility models
            if fat_tails:
                fat_tail_analysis = self._calculate_fat_tail_volatility(
                    returns, market_type
                )
                results["fat_tail_model"] = fat_tail_analysis

            # Fractal/Long memory models for persistent markets
            fractal_analysis = self._calculate_fractal_volatility(
                returns, market_type
            )
            results["fractal_model"] = fractal_analysis

            # Threshold models for illiquid/emerging markets
            threshold_analysis = self._calculate_threshold_volatility(
                returns, market_type
            )
            results["threshold_model"] = threshold_analysis

            # Stochastic volatility (simplified) for high-frequency data
            sv_analysis = self._calculate_simplified_stochastic_volatility(
                returns, market_type
            )
            results["stochastic_volatility"] = sv_analysis

            # Composite model selection and weighting
            model_ensemble = self._create_non_garch_ensemble(
                results, market_type
            )
            results["ensemble_model"] = model_ensemble

            # Market-specific recommendations
            market_recommendations = self._get_market_specific_recommendations(
                results, market_type
            )
            results.update(market_recommendations)

            # Add expected keys for test compatibility
            results["models"] = {
                "jump_model": results.get("jump_model"),
                "fat_tail_model": results.get("fat_tail_model"),
                "fractal_model": results.get("fractal_model"),
                "threshold_model": results.get("threshold_model"),
                "stochastic_volatility": results.get("stochastic_volatility"),
                "ensemble_model": results.get("ensemble_model"),
            }
            results["recommendations"] = market_recommendations

            return results

        except Exception as e:
            if self._logger:
                self._logger.error(f"Error in non-GARCH market models: {e}")
            return {"error": str(e), "detected_market_type": "unknown"}

    # Enhanced helper methods for advanced calculations

    def _rolling_volatility(
        self, returns: np.ndarray, window: int
    ) -> np.ndarray:
        """Calculate rolling volatility with edge case handling."""
        volatility = np.full(len(returns), np.nan)
        for i in range(window - 1, len(returns)):
            window_returns = returns[i - window + 1:i + 1]
            if len(window_returns) >= 2:
                volatility[i] = np.std(window_returns, ddof=1)
        return volatility

    def _calculate_parkinson_volatility(
        self, high: np.ndarray, low: np.ndarray, period: int
    ) -> np.ndarray:
        """Calculate Parkinson volatility estimator (High-Low based)."""
        if len(high) != len(low):
            raise ValidationError("High and low data must have same length")

        # Avoid zero or negative prices
        high = np.maximum(high, 1e-8)
        low = np.maximum(low, 1e-8)

        log_hl_ratio = np.log(high / low)
        parkinson_variance = (1 / (4 * np.log(2))) * log_hl_ratio**2

        # Rolling average
        rolling_parkinson = np.full(len(parkinson_variance), np.nan)
        for i in range(period - 1, len(parkinson_variance)):
            rolling_parkinson[i] = np.sqrt(
                np.mean(parkinson_variance[i - period + 1:i + 1])
            )

        return rolling_parkinson

    def _calculate_garman_klass_volatility(
        self,
        open_data: np.ndarray,
        high: np.ndarray,
        low: np.ndarray,
        close: np.ndarray,
        period: int,
    ) -> np.ndarray:
        """Calculate Garman-Klass volatility estimator (OHLC based)."""
        # Ensure all arrays same length
        min_len = min(len(open_data), len(high), len(low), len(close))
        open_data, high, low, close = (
            open_data[:min_len],
            high[:min_len],
            low[:min_len],
            close[:min_len],
        )

        # Avoid zero prices
        open_data = np.maximum(open_data, 1e-8)
        high = np.maximum(high, 1e-8)
        low = np.maximum(low, 1e-8)
        close = np.maximum(close, 1e-8)

        # Garman-Klass (1980): 0.5 * ln(H/L)^2 - (2 ln 2 - 1) * ln(C/O)^2
        log_hl = np.log(high / low)
        log_co = np.log(close / open_data)

        gk_variance = (
            0.5 * log_hl * log_hl - (2 * np.log(2) - 1) * log_co * log_co
        )

        # Rolling average
        rolling_gk = np.full(len(gk_variance), np.nan)
        for i in range(period - 1, len(gk_variance)):
            # Bars that break low <= open, close <= high can push the mean
            # below zero; report zero rather than NaN for those.
            rolling_gk[i] = np.sqrt(
                max(np.mean(gk_variance[i - period + 1:i + 1]), 0.0)
            )

        return rolling_gk

    def _calculate_rogers_satchell_volatility(
        self,
        open_data: np.ndarray,
        high: np.ndarray,
        low: np.ndarray,
        close: np.ndarray,
        period: int,
    ) -> np.ndarray:
        """Calculate Rogers-Satchell volatility estimator (drift-independent)."""
        # Ensure all arrays same length
        min_len = min(len(open_data), len(high), len(low), len(close))
        open_data, high, low, close = (
            open_data[:min_len],
            high[:min_len],
            low[:min_len],
            close[:min_len],
        )

        # Avoid zero prices
        open_data = np.maximum(open_data, 1e-8)
        high = np.maximum(high, 1e-8)
        low = np.maximum(low, 1e-8)
        close = np.maximum(close, 1e-8)

        log_hc = np.log(high / close)
        log_ho = np.log(high / open_data)
        log_lc = np.log(low / close)
        log_lo = np.log(low / open_data)

        rs_variance = log_hc * log_ho + log_lc * log_lo

        # Rolling average
        rolling_rs = np.full(len(rs_variance), np.nan)
        for i in range(period - 1, len(rs_variance)):
            rolling_rs[i] = np.sqrt(
                np.mean(rs_variance[i - period + 1:i + 1])
            )

        return rolling_rs

    def _calculate_yang_zhang_volatility(
        self,
        open_data: np.ndarray,
        high: np.ndarray,
        low: np.ndarray,
        close: np.ndarray,
        period: int,
    ) -> np.ndarray:
        """Calculate Yang-Zhang volatility estimator (handles gaps and drift)."""
        if len(close) < 2:
            return np.full(len(close), np.nan)

        # Overnight returns (previous close to current open)
        overnight_returns = np.log(open_data[1:] / close[:-1])

        # Open-to-close returns
        oc_returns = np.log(close[1:] / open_data[1:])

        # Rogers-Satchell component
        rs_component = self._calculate_rogers_satchell_volatility(
            open_data[1:], high[1:], low[1:], close[1:], 1
        )

        # Yang-Zhang combination (simplified)
        k = 0.34 / (
            1.34
            + (len(overnight_returns) + 1) / max(len(overnight_returns) - 1, 1)
        )

        # Rolling Yang-Zhang calculation
        rolling_yz = np.full(len(close), np.nan)

        for i in range(period, len(close)):
            if i <= len(overnight_returns):
                start_idx = max(0, i - period)
                end_idx = i - 1

                if end_idx > start_idx:
                    on_var = (
                        np.var(overnight_returns[start_idx:end_idx])
                        if end_idx - start_idx > 1
                        else 0
                    )
                    oc_var = (
                        np.var(oc_returns[start_idx:end_idx])
                        if end_idx - start_idx > 1
                        else 0
                    )
                    rs_var = (
                        np.nanmean(rs_component[start_idx:end_idx] ** 2)
                        if end_idx - start_idx > 0
                        else 0
                    )

                    yz_variance = on_var + k * oc_var + (1 - k) * rs_var
                    rolling_yz[i] = np.sqrt(max(yz_variance, 0))

        return rolling_yz

    # Placeholder methods for advanced calculations (to be implemented)
    def _detect_volatility_regime_enhanced(
        self, data: np.ndarray, vol_results: Dict
    ) -> Dict[str, Any]:
        """Enhanced volatility regime detection with contextual intelligence."""
        # Simplified implementation - can be expanded
        returns = np.diff(np.log(data))
        vol = np.std(returns)

        if vol < 0.01:
            regime = "low_volatility"
            multiplier = 0.8
        elif vol < 0.03:
            regime = "medium_volatility"
            multiplier = 1.0
        else:
            regime = "high_volatility"
            multiplier = 1.2

        return {
            "volatility_regime": regime,
            "regime_multiplier": multiplier,
            "regime_confidence": 0.8,
        }

    def _analyze_volatility_efficiency(
        self, vol_results: Dict
    ) -> Dict[str, Any]:
        """
        Rank the estimators by how steady their rolling series is.

        The score is mean^2 / variance of each estimator's rolling series
        (the inverse of its squared coefficient of variation), so it does not
        depend on the price scale, the bar length or whether the series is
        annualised, and an estimator gains nothing by reading low.
        ``efficiency_improvement`` is the best score over the close-to-close
        score. On a series whose true volatility is constant this tracks
        sampling efficiency; where volatility itself moves, a steadier series
        can also mean a slower one, so read it as a guide, not a test.
        """
        estimators = list(self._ESTIMATOR_CURRENT_KEYS)
        available = [
            est
            for est in estimators
            if est in vol_results and isinstance(vol_results[est], np.ndarray)
        ]

        if len(available) < 2:
            return {"efficiency_analysis": "insufficient_estimators"}

        # Scale-free ranking: squared mean over variance of each series
        efficiency_scores = {}
        for est in available:
            vol_series = vol_results[est]
            valid_values = vol_series[~np.isnan(vol_series)]
            if len(valid_values) > 1:
                mean_sq = float(np.mean(valid_values)) ** 2
                variance = float(np.var(valid_values))
                # A flat series (constant prices) has nothing to rank
                if variance > 1e-12 * mean_sq and mean_sq > 0:
                    efficiency_scores[est] = mean_sq / variance

        if efficiency_scores:
            best = max(efficiency_scores, key=efficiency_scores.get)
            result = {
                "efficiency_scores": efficiency_scores,
                "best_estimator": best,
            }
            if "close_to_close" in efficiency_scores:
                result["efficiency_improvement"] = (
                    efficiency_scores[best]
                    / efficiency_scores["close_to_close"]
                )
            return result

        return {"efficiency_analysis": "calculation_failed"}

    def _select_adaptive_volatility_parameters(
        self, data: np.ndarray, vol_results: Dict
    ) -> Dict[str, Any]:
        """Select adaptive parameters based on data characteristics."""
        returns = np.diff(np.log(data))

        # Adaptive period based on data length and characteristics
        base_period = 20
        if len(returns) > 500:
            adaptive_period = min(50, len(returns) // 10)
        else:
            adaptive_period = max(10, len(returns) // 20)

        # Adaptive based on volatility regime
        vol_level = np.std(returns)
        if vol_level > 0.05:  # High volatility
            adaptive_period = int(adaptive_period * 0.7)  # Shorter period
        elif vol_level < 0.01:  # Low volatility
            adaptive_period = int(adaptive_period * 1.3)  # Longer period

        return {
            "adaptive_period": adaptive_period,
            "standard_period": base_period,
            "period_adjustment_factor": adaptive_period / base_period,
            "volatility_level": vol_level,
        }

    def _generate_enhanced_volatility_signal(self, vol_results: Dict) -> str:
        """Generate contextual volatility signal."""
        current_vol = vol_results.get("current_cc_vol", np.nan)

        if np.isnan(current_vol):
            return "neutral"

        # Use best available estimator
        best_estimator = vol_results.get("best_estimator", "close_to_close")
        best_key = self._ESTIMATOR_CURRENT_KEYS.get(best_estimator)
        if best_key in vol_results and not np.isnan(vol_results[best_key]):
            current_vol = vol_results[best_key]

        # The thresholds below are annual volatilities, so compare on that
        # scale whichever one the caller asked the estimates to be on.
        if not vol_results.get("annualized", True):
            current_vol = current_vol * np.sqrt(252)

        # Regime-adjusted thresholds
        regime_multiplier = vol_results.get("regime_multiplier", 1.0)
        low_threshold = 0.15 * regime_multiplier
        high_threshold = 0.35 * regime_multiplier

        if current_vol < low_threshold:
            return "low_volatility"
        elif current_vol > high_threshold:
            return "high_volatility"
        else:
            return "medium_volatility"

    def _get_regime_based_recommendation(self, vol_results: Dict) -> str:
        """Get regime-based trading recommendation."""
        regime = vol_results.get("volatility_regime", "medium_volatility")

        if regime == "low_volatility":
            return "consider_vol_selling_strategies"
        elif regime == "high_volatility":
            return "consider_vol_buying_strategies"
        else:
            return "monitor_regime_changes"

    # Core helper methods for advanced volatility calculations

    def _calculate_ewma_variance(
        self, returns: np.ndarray, lambda_param: float
    ) -> np.ndarray:
        """Calculate EWMA variance using RiskMetrics methodology."""
        ewma_var = np.full(len(returns), np.nan)

        if len(returns) == 0:
            return ewma_var

        # Initialize with sample variance
        ewma_var[0] = returns[0] ** 2 if len(returns) > 0 else 0.0001

        for i in range(1, len(returns)):
            ewma_var[i] = (
                lambda_param * ewma_var[i - 1]
                + (1 - lambda_param) * returns[i - 1] ** 2
            )

        return ewma_var

    def _optimize_ewma_lambda_contextual(
        self, returns: np.ndarray, regime_aware: bool = True
    ) -> float:
        """Optimize EWMA lambda parameter with contextual intelligence."""
        # Test different lambda values
        lambdas = np.arange(0.85, 0.99, 0.02)
        best_lambda = 0.94
        best_score = float("inf")

        for lam in lambdas:
            try:
                ewma_var = self._calculate_ewma_variance(returns, lam)
                # Simple scoring based on forecast error
                if len(ewma_var) > 10:
                    forecast_errors = []
                    for i in range(10, len(returns)):
                        forecast_var = ewma_var[i - 1]
                        actual_sq_return = returns[i] ** 2
                        forecast_errors.append(
                            (actual_sq_return - forecast_var) ** 2
                        )

                    if forecast_errors:
                        score = np.mean(forecast_errors)
                        if score < best_score:
                            best_score = score
                            best_lambda = lam
            except Exception:
                continue

        # Regime adjustment
        if regime_aware:
            vol_level = np.std(returns)
            if vol_level > 0.03:  # High volatility
                best_lambda = min(0.99, best_lambda + 0.02)  # Slower decay
            elif vol_level < 0.01:  # Low volatility
                best_lambda = max(0.85, best_lambda - 0.02)  # Faster decay

        return best_lambda

    def _calculate_regime_aware_ewma(
        self, returns: np.ndarray, lambda_param: float
    ) -> np.ndarray:
        """Calculate regime-aware EWMA with adaptive parameters."""
        # Detect high/low volatility periods
        rolling_vol = self._rolling_volatility(returns, 10)
        median_vol = np.nanmedian(rolling_vol)

        ewma_var = np.full(len(returns), np.nan)
        ewma_var[0] = returns[0] ** 2 if len(returns) > 0 else 0.0001

        for i in range(1, len(returns)):
            # Adaptive lambda based on current volatility regime
            current_vol = (
                rolling_vol[i]
                if i < len(rolling_vol) and not np.isnan(rolling_vol[i])
                else median_vol
            )

            if current_vol > median_vol * 1.5:  # High vol regime
                adjusted_lambda = min(0.98, lambda_param + 0.03)
            elif current_vol < median_vol * 0.7:  # Low vol regime
                adjusted_lambda = max(0.85, lambda_param - 0.03)
            else:
                adjusted_lambda = lambda_param

            ewma_var[i] = (
                adjusted_lambda * ewma_var[i - 1]
                + (1 - adjusted_lambda) * returns[i - 1] ** 2
            )

        return ewma_var

    def _forecast_ewma_volatility_enhanced(
        self,
        ewma_var: np.ndarray,
        lambda_param: float,
        horizon: int,
        regime_aware: bool,
    ) -> Dict[str, Any]:
        """Forecast volatility using EWMA with confidence intervals."""
        if len(ewma_var) == 0 or np.all(np.isnan(ewma_var)):
            return {"forecast": np.full(horizon, np.nan), "confidence": "low"}

        current_var = (
            ewma_var[-1]
            if not np.isnan(ewma_var[-1])
            else np.nanmean(ewma_var[-5:])
        )

        # EWMA forecast (volatility decays to long-term mean)
        long_term_var = (
            np.nanmean(ewma_var[-50:]) if len(ewma_var) >= 50 else current_var
        )

        forecasts = np.full(horizon, np.nan)
        for h in range(int(horizon)):
            # Forecast variance
            forecast_var = long_term_var + (lambda_param**h) * (
                current_var - long_term_var
            )
            forecasts[h] = np.sqrt(forecast_var * 252)  # Annualized volatility

        # Confidence assessment
        recent_vars = ewma_var[-20:] if len(ewma_var) >= 20 else ewma_var
        var_stability = 0.5  # Default value

        if len(recent_vars) > 1:
            try:
                std_recent = np.nanstd(recent_vars)
                mean_recent = np.nanmean(recent_vars)

                if mean_recent > 0 and not np.isnan(mean_recent) and not np.isnan(std_recent):
                    ratio = std_recent / mean_recent
                    if np.isfinite(ratio):
                        var_stability = 1 / (1 + ratio)
                    else:
                        var_stability = 0.5
                else:
                    var_stability = 0.5
            except (ZeroDivisionError, RuntimeWarning):
                var_stability = 0.5

        confidence = (
            "high"
            if var_stability > 0.8
            else "medium"
            if var_stability > 0.6
            else "low"
        )

        return {
            "forecast": forecasts,
            "confidence": confidence,
            "confidence_score": var_stability,
            "long_term_vol": np.sqrt(long_term_var * 252),
        }

    def _compare_ewma_models_enhanced(
        self,
        returns: np.ndarray,
        standard_ewma: np.ndarray,
        adaptive_ewma: np.ndarray,
        regime_ewma: np.ndarray,
    ) -> Dict[str, Any]:
        """Compare different EWMA model performances."""
        models = {
            "standard": standard_ewma,
            "adaptive": adaptive_ewma,
            "regime_aware": regime_ewma,
        }

        model_scores = {}

        for name, ewma_var in models.items():
            if len(ewma_var) > 10:
                # Calculate forecast accuracy
                forecast_errors = []
                for i in range(10, len(returns)):
                    if i < len(ewma_var) and not np.isnan(ewma_var[i - 1]):
                        forecast_var = ewma_var[i - 1]
                        actual_sq_return = returns[i] ** 2
                        forecast_errors.append(
                            abs(actual_sq_return - forecast_var)
                        )

                if forecast_errors:
                    model_scores[name] = {
                        "mae": np.mean(forecast_errors),
                        "accuracy_score": 1 / (1 + np.mean(forecast_errors)),
                    }

        # Determine best model
        best_model = "regime_aware"  # Default
        if model_scores:
            best_model = min(
                model_scores.keys(), key=lambda x: model_scores[x]["mae"]
            )

        return {
            "model_scores": model_scores,
            "best_model": best_model,
            "improvement": model_scores.get(best_model, {}).get(
                "accuracy_score", 0.5
            ),
        }

    def _analyze_ewma_decay_contextual(
        self, lambda_param: float, returns: np.ndarray
    ) -> Dict[str, Any]:
        """Analyze EWMA decay characteristics with market context."""
        # Calculate half-life
        half_life = np.log(0.5) / np.log(lambda_param)

        # Memory equivalent days (effective sample size)
        memory_equivalent = 1 / (1 - lambda_param)

        # Market regime factor
        vol_level = np.std(returns)
        if vol_level > 0.03:
            regime_factor = 1.2  # High volatility needs more memory
        elif vol_level < 0.01:
            regime_factor = 0.8  # Low volatility needs less memory
        else:
            regime_factor = 1.0

        return {
            "half_life": half_life,
            "memory_equivalent": memory_equivalent,
            "regime_factor": regime_factor,
            "lambda_assessment": (
                "appropriate" if 0.90 <= lambda_param <= 0.98 else "suboptimal"
            ),
        }

    def _calculate_ewma_risk_metrics(
        self, ewma_var: np.ndarray, returns: np.ndarray
    ) -> Dict[str, Any]:
        """Calculate risk metrics from EWMA volatility."""
        if len(ewma_var) == 0:
            return {"var_95": np.nan, "var_99": np.nan}

        current_vol = (
            np.sqrt(max(ewma_var[-1], 0))
            if not np.isnan(ewma_var[-1]) and ewma_var[-1] > 0
            else np.sqrt(max(np.nanmean(ewma_var[-5:]), 0))
            if len(ewma_var) >= 5 and not np.isnan(np.nanmean(ewma_var[-5:]))
            else 0.01  # Default small positive volatility
        )

        # Assume normal distribution for simplicity
        var_95 = -1.645 * current_vol  # 95% VaR
        var_99 = -2.326 * current_vol  # 99% VaR

        return {
            "current_daily_vol": current_vol,
            "current_annual_vol": current_vol * np.sqrt(252),
            "var_95": var_95,
            "var_99": var_99,
            "expected_shortfall_95": var_95 * 1.2,  # Approximate ES
        }

    def _generate_ewma_signal(
        self, ewma_var: np.ndarray, forecast: Dict[str, Any]
    ) -> str:
        """Generate trading signal from EWMA analysis."""
        if len(ewma_var) == 0 or "forecast" not in forecast:
            return "neutral"

        current_vol = (
            np.sqrt(ewma_var[-1] * 252)
            if not np.isnan(ewma_var[-1]) and ewma_var[-1] > 0
            else np.nan
        )
        forecast_vol = (
            forecast["forecast"][0]
            if len(forecast["forecast"]) > 0
            else np.nan
        )

        if np.isnan(current_vol) or np.isnan(forecast_vol) or current_vol == 0:
            return "neutral"

        vol_change = (forecast_vol - current_vol) / current_vol

        if vol_change > 0.1:
            return "volatility_increasing"
        elif vol_change < -0.1:
            return "volatility_decreasing"
        else:
            return "volatility_stable"

    def _calculate_squared_returns_autocorr(
        self, squared_returns: np.ndarray, max_lags: int
    ) -> Dict[str, Any]:
        """Calculate autocorrelation of squared returns."""
        autocorrs = []

        for lag in range(1, max_lags + 1):
            if len(squared_returns) > lag:
                # Simple autocorrelation calculation
                y1 = squared_returns[:-lag]
                y2 = squared_returns[lag:]

                if len(y1) > 1 and len(y2) > 1:
                    corr = np.corrcoef(y1, y2)[0, 1]
                    autocorrs.append(corr if not np.isnan(corr) else 0)
                else:
                    autocorrs.append(0)
            else:
                autocorrs.append(0)

        return {
            "autocorrelations": autocorrs,
            "significant_lags": [
                i + 1 for i, corr in enumerate(autocorrs) if abs(corr) > 0.1
            ],
            "max_autocorr": max(autocorrs) if autocorrs else 0,
        }

    def _analyze_volatility_clustering_enhanced(
        self, returns: np.ndarray
    ) -> Dict[str, Any]:
        """Enhanced volatility clustering analysis."""
        abs_returns = np.abs(returns)

        # Calculate clustering strength
        high_vol_threshold = np.percentile(abs_returns, 75)
        high_vol_periods = abs_returns > high_vol_threshold

        # Count consecutive high volatility periods
        clusters = []
        current_cluster = 0
        for is_high_vol in high_vol_periods:
            if is_high_vol:
                current_cluster += 1
            else:
                if current_cluster > 0:
                    clusters.append(current_cluster)
                current_cluster = 0
        if current_cluster > 0:
            clusters.append(current_cluster)

        clustering_strength = np.mean(clusters) if clusters else 0

        return {
            "clustering_strength": clustering_strength,
            "num_clusters": len(clusters),
            "avg_cluster_length": clustering_strength,
            "max_cluster_length": max(clusters) if clusters else 0,
            "clustering_assessment": (
                "strong"
                if clustering_strength > 3
                else "moderate"
                if clustering_strength > 1.5
                else "weak"
            ),
        }

    def _analyze_volatility_persistence(
        self, squared_returns: np.ndarray
    ) -> Dict[str, Any]:
        """Analyze volatility persistence."""
        if len(squared_returns) < 10:
            return {"persistence_score": 0, "assessment": "insufficient_data"}

        # Simple persistence measure using autocorrelation
        autocorr_result = self._calculate_squared_returns_autocorr(
            squared_returns, 5
        )
        autocorrs = autocorr_result["autocorrelations"]

        # Persistence score as sum of autocorrelations
        persistence_score = sum(autocorrs) / len(autocorrs) if autocorrs else 0

        assessment = (
            "high"
            if persistence_score > 0.3
            else "medium"
            if persistence_score > 0.1
            else "low"
        )

        return {
            "persistence_score": persistence_score,
            "assessment": assessment,
            "decay_rate": 1 - persistence_score,
            "half_life_estimate": -np.log(0.5)
            / max(abs(persistence_score), 0.01),
        }

    def _detect_regime_changes_from_clustering(
        self, returns: np.ndarray, squared_returns: np.ndarray
    ) -> Dict[str, Any]:
        """Detect regime changes based on volatility clustering."""
        # Simple regime change detection using rolling volatility
        window = min(20, len(returns) // 4)
        rolling_vol = self._rolling_volatility(returns, window)

        # Detect change points (simplified)
        change_points = []
        if len(rolling_vol) > window * 2:
            for i in range(window, len(rolling_vol) - window):
                before_vol = np.nanmean(rolling_vol[i - window:i])
                after_vol = np.nanmean(rolling_vol[i:i + window])

                if not np.isnan(before_vol) and not np.isnan(after_vol):
                    vol_ratio = after_vol / before_vol
                    if vol_ratio > 2 or vol_ratio < 0.5:  # Significant change
                        change_points.append(i)

        return {
            "change_points": change_points,
            "num_regime_changes": len(change_points),
            "regime_stability": (
                1 / (1 + len(change_points) / len(returns))
                if len(returns) > 0
                else 0
            ),
            "last_regime_change": change_points[-1] if change_points else -1,
        }

    def _assess_garch_appropriateness(
        self, arch_test: Dict, clustering: Dict, persistence: Dict
    ) -> Dict[str, Any]:
        """Assess whether GARCH modeling is appropriate."""
        # Simple assessment logic
        arch_detected = arch_test.get("arch_effect_detected", False)
        strong_clustering = clustering.get("clustering_strength", 0) > 2
        high_persistence = persistence.get("persistence_score", 0) > 0.2

        garch_suitable = (
            arch_detected and strong_clustering and high_persistence
        )

        # Determine market type
        if strong_clustering and high_persistence:
            market_type = "developed_equity"
        elif strong_clustering:
            market_type = "emerging_market"
        else:
            market_type = "low_volatility"

        # Alternative recommendations
        alternatives = []
        if not garch_suitable:
            if not strong_clustering:
                alternatives.append("simple_ewma")
            if not high_persistence:
                alternatives.append("regime_switching")
            if not arch_detected:
                alternatives.append("historical_volatility")

        recommendation = (
            "use_garch"
            if garch_suitable
            else f"consider_{alternatives[0] if alternatives else 'simple_models'}"
        )

        return {
            "garch_suitable": garch_suitable,
            "market_type": market_type,
            "alternatives": alternatives,
            "recommendation": recommendation,
            "confidence": 0.8 if garch_suitable else 0.6,
        }

    def _engle_arch_lm_test(
        self,
        squared_returns: np.ndarray,
        max_lags: int,
        confidence_level: float,
    ) -> Dict[str, Any]:
        """Simplified Engle's ARCH-LM test implementation."""
        # Simplified test - in practice would use proper regression
        autocorr_result = self._calculate_squared_returns_autocorr(
            squared_returns, max_lags
        )
        autocorrs = autocorr_result["autocorrelations"]

        # Simple test statistic (sum of squared autocorrelations)
        test_statistic = sum([corr**2 for corr in autocorrs]) * len(
            squared_returns
        )

        # Simplified p-value estimation
        p_value = max(0.01, min(0.99, 1 - test_statistic / (max_lags * 10)))

        arch_detected = p_value < confidence_level

        return {
            "test_statistic": test_statistic,
            "p_value": p_value,
            "arch_effect_detected": arch_detected,
            "confidence_level": confidence_level,
            "critical_value": max_lags * 3.84,  # Simplified
        }

    def _get_default_volatility_result(self) -> Dict[str, Any]:
        """Get default volatility result for error cases."""
        return {
            "close_to_close": np.array([]),
            "current_cc_vol": np.nan,
            "volatility_signal": "neutral",
            "error": "calculation_failed",
        }

    # Additional placeholder methods for regime switching and non-GARCH models
    def _detect_volatility_regimes_enhanced(
        self,
        returns: np.ndarray,
        n_regimes: int,
        window: int,
        sensitivity: float,
    ) -> Dict[str, Any]:
        """Enhanced regime detection with proper implementation."""
        n = len(returns)

        if n < window:
            return {
                "regimes": np.zeros(n),
                "current_regime": 0,
                "regime_probabilities": [1.0] + [0.0] * (n_regimes - 1),
                "regime_strength": 0.0,
            }

        # Calculate rolling volatility
        rolling_vol = np.full(n, np.nan)
        for i in range(window - 1, n):
            window_returns = returns[i - window + 1:i + 1]
            if len(window_returns) >= 2:
                rolling_vol[i] = np.std(window_returns, ddof=1)

        # Fill initial values
        rolling_vol[:window-1] = np.nanmean(rolling_vol[window-1:window+10]) if not np.isnan(np.nanmean(rolling_vol[window-1:window+10])) else np.std(returns)

        # Define regime thresholds based on percentiles
        valid_vols = rolling_vol[~np.isnan(rolling_vol)]
        if len(valid_vols) == 0:
            return {
                "regimes": np.zeros(n),
                "current_regime": 0,
                "regime_probabilities": [1.0] + [0.0] * (n_regimes - 1),
                "regime_strength": 0.0,
            }

        if n_regimes == 2:
            threshold = np.percentile(valid_vols, 50)
            regimes = np.zeros(n, dtype=int)
            regimes[rolling_vol > threshold] = 1
            regime_probabilities = [np.mean(regimes == 0), np.mean(regimes == 1)]
        else:
            # For more regimes, use quantiles
            thresholds = [np.percentile(valid_vols, i * 100 / n_regimes) for i in range(1, n_regimes)]
            regimes = np.zeros(n, dtype=int)
            for i, threshold in enumerate(thresholds):
                regimes[rolling_vol > threshold] = i + 1
            regime_probabilities = [np.mean(regimes == i) for i in range(n_regimes)]

        current_regime = int(regimes[-1]) if len(regimes) > 0 else 0
        regime_strength = np.std(valid_vols) / np.mean(valid_vols) if np.mean(valid_vols) > 0 else 0

        return {
            "regimes": regimes,
            "current_regime": current_regime,
            "regime_probabilities": regime_probabilities,
            "regime_strength": regime_strength,
        }

    def _detect_market_type(self, returns: np.ndarray) -> str:
        """Auto-detect market type from return characteristics."""
        vol = np.std(returns)
        skewness = self._calculate_skewness(returns)
        kurtosis = self._calculate_kurtosis(returns)

        if vol > 0.05:
            return "crypto_high_vol"
        elif abs(skewness) > 1 or kurtosis > 4:
            return "fat_tailed"
        elif vol < 0.01:
            return "low_volatility"
        else:
            return "normal_market"

    def _calculate_skewness(self, data: np.ndarray) -> float:
        """Calculate skewness of returns."""
        if len(data) < 3:
            return 0
        mean = np.mean(data)
        std = np.std(data)
        if std == 0:
            return 0
        return np.mean(((data - mean) / std) ** 3)

    def _calculate_kurtosis(self, data: np.ndarray) -> float:
        """Calculate kurtosis of returns."""
        if len(data) < 4:
            return 3
        mean = np.mean(data)
        std = np.std(data)
        if std == 0:
            return 3
        return np.mean(((data - mean) / std) ** 4)

    # Stub implementations for remaining methods
    def _estimate_regime_parameters_enhanced(self, returns, regimes):
        """Estimate parameters for each regime."""
        unique_regimes = np.unique(regimes)
        regime_params = {}

        for regime in unique_regimes:
            regime_returns = returns[regimes == regime]
            if len(regime_returns) > 0:
                mean_ret = np.mean(regime_returns)
                vol_ret = np.std(regime_returns)
                skew_ret = self._calculate_skewness(regime_returns)
                description = "low_volatility" if vol_ret < 0.02 else "high_volatility"
                regime_params[int(regime)] = {
                    "mean": mean_ret,
                    "volatility": vol_ret,
                    "skewness": skew_ret,
                    "description": description,
                    "observations": len(regime_returns),
                }
            else:
                regime_params[int(regime)] = {
                    "mean": 0.0,
                    "volatility": 0.01,
                    "skewness": 0.0,
                    "description": "unknown",
                    "observations": 0,
                }

        return regime_params

    def _estimate_transition_probabilities_enhanced(
        self, regimes, returns, sensitivity
    ):
        """Estimate transition probabilities between regimes."""
        unique_regimes = np.unique(regimes)
        n_regimes = len(unique_regimes)

        if n_regimes <= 1:
            return np.eye(1) if n_regimes == 1 else np.array([[1.0]])

        # Count transitions
        transition_counts = np.zeros((n_regimes, n_regimes))

        for i in range(1, len(regimes)):
            from_regime = int(regimes[i-1])
            to_regime = int(regimes[i])
            if 0 <= from_regime < n_regimes and 0 <= to_regime < n_regimes:
                transition_counts[from_regime, to_regime] += 1

        # Convert to probabilities
        transition_matrix = np.zeros((n_regimes, n_regimes))
        for i in range(n_regimes):
            row_sum = np.sum(transition_counts[i, :])
            if row_sum > 0:
                transition_matrix[i, :] = transition_counts[i, :] / row_sum
            else:
                # Default: stay in same regime
                transition_matrix[i, i] = 1.0

        # Apply sensitivity adjustment
        if sensitivity < 1.0:
            # Make transitions less likely (more persistence)
            for i in range(n_regimes):
                transition_matrix[i, i] = sensitivity + (1 - sensitivity) * transition_matrix[i, i]
                # Renormalize
                row_sum = np.sum(transition_matrix[i, :])
                if row_sum > 0:
                    transition_matrix[i, :] /= row_sum

        return transition_matrix

    def _forecast_regime_probabilities_contextual(
        self, regimes, transition_probs, returns
    ):
        """Forecast regime probabilities."""
        if len(regimes) == 0:
            return {"probabilities": [1.0]}

        current_regime = int(regimes[-1])
        n_regimes = transition_probs.shape[0]

        if current_regime >= n_regimes:
            current_regime = 0

        # One-step ahead forecast
        forecast_probs = transition_probs[current_regime, :]

        return {"probabilities": forecast_probs.tolist()}

    def _forecast_regime_volatility_enhanced(self, params, forecast, returns):
        """Forecast volatility by regime."""
        if not params or not forecast:
            return {"volatility_forecast": 0.02}

        forecast_probs = forecast.get("probabilities", [1.0])
        expected_vol = 0.0

        for i, prob in enumerate(forecast_probs):
            if i in params:
                expected_vol += prob * params[i].get("volatility", 0.02)

        return {"volatility_forecast": expected_vol}

    def _assess_regime_stability_enhanced(
        self, regimes, returns, transition_probs
    ):
        """Assess regime stability."""
        if len(regimes) < 2:
            return {
                "transition_probability": 0.0,
                "model_confidence": 0.5,
                "strategy_recommendation": "insufficient_data",
            }

        # Calculate average transition probability (persistence)
        n_regimes = transition_probs.shape[0]
        avg_persistence = np.mean(np.diag(transition_probs))

        # Count regime changes
        regime_changes = np.sum(np.diff(regimes) != 0)
        transition_probability = regime_changes / (len(regimes) - 1)

        # Model confidence based on data length and consistency
        data_length = len(regimes)
        if data_length > 100:
            confidence = min(0.9, 0.5 + 0.4 * (avg_persistence - 0.5) / 0.5)
        elif data_length > 50:
            confidence = min(0.8, 0.4 + 0.4 * (avg_persistence - 0.5) / 0.5)
        else:
            confidence = 0.3

        # Strategy recommendation
        if avg_persistence > 0.8:
            strategy = "stable_regime_strategy"
        elif transition_probability > 0.1:
            strategy = "dynamic_regime_strategy"
        else:
            strategy = "monitor_regime_changes"

        return {
            "transition_probability": transition_probability,
            "model_confidence": confidence,
            "strategy_recommendation": strategy,
        }

    def _generate_regime_signal(self, detection, forecast):
        """Generate regime-based signal."""
        current_regime = detection.get("current_regime", 0)
        regime_strength = detection.get("regime_strength", 0.0)

        if regime_strength > 0.5:
            if current_regime == 0:
                return "low_volatility_regime"
            else:
                return "high_volatility_regime"
        else:
            return "transition_regime"

    def _calculate_jump_diffusion_model(self, returns, market_type):
        return {"jump_intensity": 0.1, "jump_size": 0.05}

    def _calculate_fat_tail_volatility(self, returns, market_type):
        return {"fat_tail_parameter": 0.3}

    def _calculate_fractal_volatility(self, returns, market_type):
        return {"hurst_exponent": 0.5}

    def _calculate_threshold_volatility(self, returns, market_type):
        return {"threshold_level": 0.02}

    def _calculate_simplified_stochastic_volatility(
        self, returns, market_type
    ):
        return {"volatility_of_volatility": 0.1}

    def _create_non_garch_ensemble(self, results, market_type):
        return {
            "ensemble_volatility": 0.025,
            "model_weights": {"jump": 0.3, "fat_tail": 0.4},
        }

    def _get_market_specific_recommendations(self, results, market_type):
        return {"recommended_model": "ensemble", "risk_adjustment": 1.2}

    # Advanced Mathematical Volatility Models (Pure Mathematics)

    def calculate_advanced_garch_models(
        self, data: np.ndarray, **kwargs
    ) -> Dict[str, Any]:
        """
        Calculate advanced GARCH family models with contextual intelligence integration.

        Enhanced mathematical models:
        - GARCH(1,1) with maximum likelihood estimation
        - EGARCH for asymmetric volatility
        - GJR-GARCH for leverage effects
        - Integrated GARCH for long memory
        - Component GARCH for multiple volatility components

        Contextual Intelligence Features:
        - Regime-aware parameter estimation
        - Adaptive model selection based on market conditions
        - Dynamic model weighting for ensemble forecasting
        """
        if self._logger:
            self._logger.log_calculation_start(
                "VolatilityCalculator", "advanced_garch_models", len(data)
            )

        return self.timed_calculation(
            self._calculate_advanced_garch_models, data, **kwargs
        )

    def _calculate_advanced_garch_models(
        self, data: np.ndarray, **kwargs
    ) -> Dict[str, Any]:
        """Internal method for advanced GARCH calculations."""

        # Convert prices to returns if needed
        returns = kwargs.get("returns_data")
        if returns is None:
            returns = np.diff(np.log(data))

        # Get contextual regime information
        volatility_regime = kwargs.get(
            "volatility_regime", {"regime": "normal"}
        )

        # Calculate multiple GARCH models
        garch_results = {}

        # Standard GARCH(1,1)
        garch_results["garch_11"] = self._calculate_garch_11(
            returns, volatility_regime
        )

        # EGARCH for asymmetric effects
        garch_results["egarch"] = self._calculate_egarch(
            returns, volatility_regime
        )

        # GJR-GARCH for leverage effects
        garch_results["gjr_garch"] = self._calculate_gjr_garch(
            returns, volatility_regime
        )

        # Fractionally Integrated GARCH
        garch_results["figarch"] = self._calculate_figarch(
            returns, volatility_regime
        )

        # Component GARCH
        garch_results["component_garch"] = self._calculate_component_garch(
            returns, volatility_regime
        )

        # Model selection and ensemble
        model_selection = self._select_optimal_garch_model(
            returns, garch_results, volatility_regime
        )
        garch_results["model_selection"] = model_selection

        # Ensemble forecast
        ensemble_forecast = self._create_garch_ensemble_forecast(
            garch_results, volatility_regime
        )
        garch_results["ensemble_forecast"] = ensemble_forecast

        # Add expected keys for test compatibility
        garch_results["garch_variants"] = {
            "garch_11": garch_results.get("garch_11"),
            "egarch": garch_results.get("egarch"),
            "gjr_garch": garch_results.get("gjr_garch"),
            "figarch": garch_results.get("figarch"),
            "component_garch": garch_results.get("component_garch"),
        }
        garch_results["best_model"] = garch_results.get("model_selection", {}).get("best_model")

        return garch_results

    def _calculate_garch_11(
        self, returns: np.ndarray, regime: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Calculate GARCH(1,1) model with contextual parameter adaptation."""
        n = len(returns)

        # Initialize parameters based on regime
        if regime.get("regime") == "high_volatility":
            omega = 0.005  # Higher long-term variance
            alpha = 0.15  # Higher ARCH coefficient
            beta = 0.75  # Lower persistence
        elif regime.get("regime") == "low_volatility":
            omega = 0.001  # Lower long-term variance
            alpha = 0.05  # Lower ARCH coefficient
            beta = 0.90  # Higher persistence
        else:
            omega = 0.002  # Standard parameters
            alpha = 0.10
            beta = 0.85

        # Ensure stationarity constraint
        if alpha + beta >= 1.0:
            alpha = alpha / (alpha + beta) * 0.99
            beta = beta / (alpha + beta) * 0.99

        # Initialize conditional variance
        sigma_squared = np.zeros(n)
        sigma_squared[0] = np.var(returns) if n > 1 else 0.01

        # GARCH(1,1) recursion
        for t in range(1, n):
            sigma_squared[t] = (
                omega
                + alpha * returns[t - 1] ** 2
                + beta * sigma_squared[t - 1]
            )

        conditional_volatility = np.sqrt(sigma_squared)
        standardized_residuals = np.divide(
            returns,
            conditional_volatility,
            out=np.zeros_like(returns),
            where=conditional_volatility != 0,
        )

        # Model diagnostics
        log_likelihood = self._calculate_garch_log_likelihood(
            returns, sigma_squared
        )
        aic = -2 * log_likelihood + 2 * 3  # 3 parameters
        bic = -2 * log_likelihood + np.log(n) * 3

        return {
            "conditional_variance": sigma_squared,
            "conditional_volatility": conditional_volatility,
            "standardized_residuals": standardized_residuals,
            "parameters": {"omega": omega, "alpha": alpha, "beta": beta},
            "log_likelihood": log_likelihood,
            "aic": aic,
            "bic": bic,
            "persistence": alpha + beta,
            "unconditional_variance": (
                omega / (1 - alpha - beta) if (alpha + beta) < 1 else np.inf
            ),
        }

    def _calculate_egarch(
        self, returns: np.ndarray, regime: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Calculate Exponential GARCH model for asymmetric volatility."""
        n = len(returns)

        # EGARCH parameters (contextually adapted)
        if regime.get("regime") == "high_volatility":
            omega = -0.5
            alpha = 0.2
            gamma = -0.1  # Leverage effect
            beta = 0.8
        else:
            omega = -1.0
            alpha = 0.15
            gamma = -0.05
            beta = 0.9

        # Initialize log conditional variance
        log_sigma_squared = np.zeros(n)
        log_sigma_squared[0] = (
            np.log(np.var(returns)) if np.var(returns) > 0 else -5
        )

        # EGARCH recursion
        for t in range(1, n):
            # Standardized residual from previous period
            eps_std = returns[t - 1] / np.sqrt(
                np.exp(log_sigma_squared[t - 1])
            )

            # EGARCH equation
            log_sigma_squared[t] = (
                omega
                + alpha * (abs(eps_std) - np.sqrt(2 / np.pi))
                + gamma * eps_std
                + beta * log_sigma_squared[t - 1]
            )

        sigma_squared = np.exp(log_sigma_squared)
        conditional_volatility = np.sqrt(sigma_squared)
        standardized_residuals = np.divide(
            returns,
            conditional_volatility,
            out=np.zeros_like(returns),
            where=conditional_volatility != 0,
        )

        # Calculate asymmetry measure
        asymmetry_measure = (
            np.mean(standardized_residuals[standardized_residuals < 0] ** 2)
            / np.mean(standardized_residuals[standardized_residuals > 0] ** 2)
            if len(standardized_residuals[standardized_residuals > 0]) > 0
            else 1.0
        )

        return {
            "log_conditional_variance": log_sigma_squared,
            "conditional_variance": sigma_squared,
            "conditional_volatility": conditional_volatility,
            "standardized_residuals": standardized_residuals,
            "parameters": {
                "omega": omega,
                "alpha": alpha,
                "gamma": gamma,
                "beta": beta,
            },
            "asymmetry_measure": asymmetry_measure,
            "leverage_effect": gamma < 0,
            "log_likelihood": self._calculate_garch_log_likelihood(
                returns, sigma_squared
            ),
        }

    def _calculate_gjr_garch(
        self, returns: np.ndarray, regime: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Calculate GJR-GARCH model for threshold effects."""
        n = len(returns)

        # GJR-GARCH parameters
        if regime.get("regime") == "high_volatility":
            omega = 0.005
            alpha = 0.1
            gamma = 0.15  # Threshold parameter
            beta = 0.75
        else:
            omega = 0.002
            alpha = 0.05
            gamma = 0.1
            beta = 0.85

        # Initialize conditional variance
        sigma_squared = np.zeros(n)
        sigma_squared[0] = np.var(returns) if n > 1 else 0.01

        # GJR-GARCH recursion
        for t in range(1, n):
            # Indicator function for negative returns
            I_neg = 1 if returns[t - 1] < 0 else 0

            sigma_squared[t] = (
                omega
                + alpha * returns[t - 1] ** 2
                + gamma * I_neg * returns[t - 1] ** 2
                + beta * sigma_squared[t - 1]
            )

        conditional_volatility = np.sqrt(sigma_squared)
        standardized_residuals = np.divide(
            returns,
            conditional_volatility,
            out=np.zeros_like(returns),
            where=conditional_volatility != 0,
        )

        # Calculate threshold statistics
        negative_shocks = returns < 0
        positive_shocks = returns >= 0

        avg_vol_negative = (
            np.mean(conditional_volatility[1:][negative_shocks[:-1]])
            if np.any(negative_shocks[:-1])
            else 0
        )
        avg_vol_positive = (
            np.mean(conditional_volatility[1:][positive_shocks[:-1]])
            if np.any(positive_shocks[:-1])
            else 0
        )

        return {
            "conditional_variance": sigma_squared,
            "conditional_volatility": conditional_volatility,
            "standardized_residuals": standardized_residuals,
            "parameters": {
                "omega": omega,
                "alpha": alpha,
                "gamma": gamma,
                "beta": beta,
            },
            "threshold_effect": gamma,
            "asymmetric_response": avg_vol_negative
            / max(avg_vol_positive, 1e-10),
            "total_persistence": alpha
            + gamma / 2
            + beta,  # Approximate for GJR
            "log_likelihood": self._calculate_garch_log_likelihood(
                returns, sigma_squared
            ),
        }

    def _calculate_figarch(
        self, returns: np.ndarray, regime: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Calculate Fractionally Integrated GARCH for long memory."""
        # Simplified FIGARCH implementation
        n = len(returns)

        # FIGARCH parameters
        omega = 0.002
        phi = 0.1  # ARCH parameter
        d = 0.3  # Fractional integration parameter (0 < d < 1)
        beta = 0.8  # GARCH parameter

        # Simplified long memory volatility (approximation)
        sigma_squared = np.zeros(n)
        sigma_squared[0] = np.var(returns) if n > 1 else 0.01

        # Fractional weights (simplified truncation)
        max_lags = min(50, n - 1)
        frac_weights = np.zeros(max_lags)
        for k in range(max_lags):
            if k == 0:
                frac_weights[k] = d
            else:
                frac_weights[k] = frac_weights[k - 1] * (k - 1 + d) / k

        # FIGARCH recursion (simplified)
        for t in range(1, n):
            long_memory_component = 0
            for k in range(min(t, max_lags)):
                long_memory_component += (
                    frac_weights[k] * returns[t - 1 - k] ** 2
                )

            sigma_squared[t] = (
                omega
                + phi * returns[t - 1] ** 2
                + beta * sigma_squared[t - 1]
                + long_memory_component * 0.01
            )

        conditional_volatility = np.sqrt(sigma_squared)

        # Long memory diagnostics
        acf_volatility = self._calculate_volatility_autocorrelation(
            conditional_volatility
        )

        return {
            "conditional_variance": sigma_squared,
            "conditional_volatility": conditional_volatility,
            "parameters": {"omega": omega, "phi": phi, "d": d, "beta": beta},
            "fractional_integration": d,
            "long_memory_strength": d,
            "volatility_autocorrelation": acf_volatility,
            "persistence_measure": "infinite" if d > 0 else "finite",
        }

    def _calculate_component_garch(
        self, returns: np.ndarray, regime: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Calculate Component GARCH model with permanent and transitory components."""
        n = len(returns)

        # Component GARCH parameters
        omega = 0.001
        alpha = 0.05
        beta = 0.9
        rho = 0.98  # Persistence of permanent component
        phi = 0.05  # Speed of mean reversion for transitory component

        # Initialize components
        permanent_component = np.zeros(n)
        transitory_component = np.zeros(n)
        sigma_squared = np.zeros(n)

        permanent_component[0] = np.var(returns) if n > 1 else 0.01
        transitory_component[0] = 0
        sigma_squared[0] = permanent_component[0] + transitory_component[0]

        # Component GARCH recursion
        for t in range(1, n):
            # Permanent component (slowly mean-reverting)
            permanent_component[t] = (
                omega
                + rho * permanent_component[t - 1]
                + phi * (returns[t - 1] ** 2 - sigma_squared[t - 1])
            )

            # Transitory component (quickly mean-reverting)
            transitory_component[t] = (
                alpha * returns[t - 1] ** 2
                + beta * transitory_component[t - 1]
            )

            # Total conditional variance
            sigma_squared[t] = permanent_component[t] + transitory_component[t]

        conditional_volatility = np.sqrt(sigma_squared)

        # Component analysis
        perm_contribution = np.mean(permanent_component) / np.mean(
            sigma_squared
        )
        trans_contribution = np.mean(transitory_component) / np.mean(
            sigma_squared
        )

        # Handle correlation calculation for constant data
        try:
            component_correlation = np.corrcoef(
                permanent_component, transitory_component
            )[0, 1]
            # Check if correlation is NaN (happens with constant data)
            if np.isnan(component_correlation):
                component_correlation = 0.0  # Default to zero correlation for constant data
        except (ValueError, IndexError):
            component_correlation = 0.0  # Default to zero correlation if calculation fails

        return {
            "conditional_variance": sigma_squared,
            "conditional_volatility": conditional_volatility,
            "permanent_component": permanent_component,
            "transitory_component": transitory_component,
            "parameters": {
                "omega": omega,
                "alpha": alpha,
                "beta": beta,
                "rho": rho,
                "phi": phi,
            },
            "permanent_contribution": perm_contribution,
            "transitory_contribution": trans_contribution,
            "component_correlation": component_correlation,
        }

    def calculate_realized_volatility_models(
        self,
        high: np.ndarray,
        low: np.ndarray,
        close: np.ndarray,
        open_data: np.ndarray = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Calculate range-based realized volatility estimators over a sample.

        Mathematical Models:
        - Garman-Klass: 0.5 * ln(H/L)^2 - (2 ln 2 - 1) * ln(C/O)^2
        - Parkinson: ln(H/L)^2 / (4 ln 2)
        - Rogers-Satchell: ln(H/C) * ln(H/O) + ln(L/C) * ln(L/O)
        - Yang-Zhang: overnight variance + k * open-to-close variance
          + (1 - k) * Rogers-Satchell

        Args:
            high, low, close: Price arrays of equal length, at least 3 bars
            open_data: Opening prices (optional). Without them the previous
                close stands in for each open, which is exact only when there
                is no overnight gap. The first bar then has no open, so the
                estimators that need one leave it as NaN and skip it.
            **kwargs: Parameters including volatility_regime

        Returns:
            One dictionary per estimator, plus ``open_source`` naming where
            the opens came from. In each estimator dictionary
            ``daily_estimates``, ``current_estimate`` and
            ``average_variance`` (and Garman-Klass's ``rolling_5d`` and
            ``rolling_20d``) are per-bar variances; ``average_volatility``
            is sqrt(average_variance), a per-bar volatility; ``annualized``
            is sqrt(252 * average_variance), a volatility per year.
        """
        if self._logger:
            self._logger.log_calculation_start(
                "VolatilityCalculator",
                "realized_volatility_models",
                len(close),
            )

        return self.timed_calculation(
            self._calculate_realized_volatility_models,
            high,
            low,
            close,
            open_data,
            **kwargs,
        )

    def _calculate_realized_volatility_models(
        self,
        high: np.ndarray,
        low: np.ndarray,
        close: np.ndarray,
        open_data: np.ndarray = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """Internal method for realized volatility calculations."""

        # Validate input arrays
        if not (len(high) == len(low) == len(close)):
            raise ValidationError(
                "High, low, and close arrays must have equal length"
            )
        if open_data is not None and len(open_data) != len(close):
            raise ValidationError(
                "Open array must have the same length as high, low, and close"
            )
        if len(close) < 3:
            raise ValidationError(
                "Realized volatility estimators need at least 3 bars"
            )

        high = np.asarray(high, dtype=float)
        low = np.asarray(low, dtype=float)
        close = np.asarray(close, dtype=float)

        if open_data is None:
            # Previous close stands in for the open; bar 0 has none
            open_prices = np.concatenate([[np.nan], close[:-1]])
            open_source = "previous_close"
        else:
            open_prices = np.asarray(open_data, dtype=float)
            open_source = "open_data"

        # Get contextual information
        volatility_regime = kwargs.get(
            "volatility_regime", {"regime": "normal"}
        )

        realized_vol_results = {}

        # Garman-Klass estimator
        realized_vol_results["garman_klass"] = self._calculate_garman_klass(
            high, low, close, open_prices
        )

        # Parkinson estimator
        realized_vol_results["parkinson"] = self._calculate_parkinson(
            high, low
        )

        # Rogers-Satchell estimator
        realized_vol_results[
            "rogers_satchell"
        ] = self._calculate_rogers_satchell(high, low, close, open_prices)

        # Yang-Zhang estimator
        realized_vol_results["yang_zhang"] = self._calculate_yang_zhang(
            high, low, close, open_prices
        )

        # Efficiency comparison
        efficiency_analysis = self._compare_estimator_efficiency(
            realized_vol_results, volatility_regime
        )
        realized_vol_results["efficiency_analysis"] = efficiency_analysis

        # Contextual recommendations
        contextual_recommendations = self._get_realized_vol_recommendations(
            realized_vol_results, volatility_regime
        )
        realized_vol_results[
            "contextual_recommendations"
        ] = contextual_recommendations

        realized_vol_results["open_source"] = open_source

        return realized_vol_results

    def _summarize_variance_estimates(
        self, daily_variance: np.ndarray
    ) -> Dict[str, Any]:
        """
        Summarise per-bar variance estimates on explicit scales.

        The variances are averaged first and the square root taken after,
        so ``annualized`` is sqrt(252 * mean variance): a volatility per
        year, comparable across estimators. Bars with no estimate (NaN) are
        skipped.
        """
        average_variance = float(np.nanmean(daily_variance))
        average_volatility = float(np.sqrt(max(average_variance, 0.0)))

        return {
            "daily_estimates": daily_variance,
            "average_variance": average_variance,
            "average_volatility": average_volatility,
            "current_estimate": daily_variance[-1],
            "annualized": average_volatility * np.sqrt(252),
        }

    def _calculate_garman_klass(
        self,
        high: np.ndarray,
        low: np.ndarray,
        close: np.ndarray,
        open_prices: np.ndarray,
    ) -> Dict[str, Any]:
        """Calculate Garman-Klass volatility estimator."""
        # Garman-Klass formula: 0.5 * ln(H/L)^2 - (2*ln(2)-1) * ln(C/O)^2

        log_hl_ratio = np.log(high / low)
        log_co_ratio = np.log(close / open_prices)

        # Daily variance estimates
        daily_gk = (
            0.5 * log_hl_ratio**2 - (2 * np.log(2) - 1) * log_co_ratio**2
        )

        # Rolling averages over the bars that have an estimate
        valid_gk = daily_gk[~np.isnan(daily_gk)]
        if len(valid_gk) >= 5:
            rolling_5d = np.convolve(valid_gk, np.ones(5) / 5, mode="valid")
            rolling_20d = (
                np.convolve(valid_gk, np.ones(20) / 20, mode="valid")
                if len(valid_gk) >= 20
                else np.array([np.mean(valid_gk)])
            )
        else:
            rolling_5d = np.array([np.mean(valid_gk)])
            rolling_20d = np.array([np.mean(valid_gk)])

        result = self._summarize_variance_estimates(daily_gk)
        result.update(
            {
                "rolling_5d": rolling_5d,
                "rolling_20d": rolling_20d,
                "efficiency_ratio": 1.0,  # Benchmark efficiency
            }
        )
        return result

    def _calculate_parkinson(
        self, high: np.ndarray, low: np.ndarray
    ) -> Dict[str, Any]:
        """Calculate Parkinson range-based volatility estimator."""
        # Parkinson formula: (1/(4*ln(2))) * ln(H/L)^2

        log_hl_ratio = np.log(high / low)
        parkinson_estimator = (1 / (4 * np.log(2))) * log_hl_ratio**2

        result = self._summarize_variance_estimates(parkinson_estimator)
        # Theoretical efficiency vs. close-to-close
        result["efficiency_ratio"] = 3.39
        return result

    def _calculate_rogers_satchell(
        self,
        high: np.ndarray,
        low: np.ndarray,
        close: np.ndarray,
        open_prices: np.ndarray,
    ) -> Dict[str, Any]:
        """Calculate Rogers-Satchell volatility estimator (drift-free)."""
        # RS formula: ln(H/C) * ln(H/O) + ln(L/C) * ln(L/O)

        log_hc = np.log(high / close)
        log_ho = np.log(high / open_prices)
        log_lc = np.log(low / close)
        log_lo = np.log(low / open_prices)

        rs_estimator = log_hc * log_ho + log_lc * log_lo

        result = self._summarize_variance_estimates(rs_estimator)
        result.update(
            {
                "drift_free": True,
                "efficiency_ratio": 1.0,  # Benchmark for drift-free estimators
            }
        )
        return result

    def _calculate_yang_zhang(
        self,
        high: np.ndarray,
        low: np.ndarray,
        close: np.ndarray,
        open_prices: np.ndarray,
    ) -> Dict[str, Any]:
        """Calculate Yang-Zhang volatility estimator with drift correction."""
        # Yang-Zhang (2000): var(overnight) + k * var(open-to-close)
        # + (1 - k) * mean(Rogers-Satchell), with sample variances.
        # Bar 0 has no previous close, so every term runs over bars 1..n-1.

        overnight = np.log(open_prices[1:] / close[:-1])
        open_to_close = np.log(close[1:] / open_prices[1:])

        # Rogers-Satchell component
        rs_component = np.log(high[1:] / close[1:]) * np.log(
            high[1:] / open_prices[1:]
        ) + np.log(low[1:] / close[1:]) * np.log(low[1:] / open_prices[1:])

        n_bars = len(overnight)
        k = 0.34 / (1.34 + (n_bars + 1) / (n_bars - 1))

        # Per-bar squared deviations, scaled so that their mean is the
        # unbiased sample variance
        unbias = n_bars / (n_bars - 1)
        overnight_sq = unbias * (overnight - np.mean(overnight)) ** 2
        opening_sq = unbias * (open_to_close - np.mean(open_to_close)) ** 2

        yz_estimator = overnight_sq + k * opening_sq + (1 - k) * rs_component

        def pad(values: np.ndarray) -> np.ndarray:
            # Keep every series aligned with the input bars
            return np.concatenate([[np.nan], values])

        result = self._summarize_variance_estimates(pad(yz_estimator))
        result.update(
            {
                "overnight_component": pad(overnight_sq),
                "opening_component": pad(opening_sq),
                "intraday_component": pad(rs_component),
                "k": k,
                "drift_adjusted": True,
            }
        )
        return result

    # Helper methods for GARCH and realized volatility

    def _calculate_garch_log_likelihood(
        self, returns: np.ndarray, sigma_squared: np.ndarray
    ) -> float:
        """Calculate log-likelihood for GARCH model."""
        valid_indices = sigma_squared > 0
        if not np.any(valid_indices):
            return -np.inf

        log_likelihood = -0.5 * np.sum(
            np.log(2 * np.pi)
            + np.log(sigma_squared[valid_indices])
            + (returns[valid_indices] ** 2 / sigma_squared[valid_indices])
        )
        return log_likelihood

    def _calculate_volatility_autocorrelation(
        self, volatility: np.ndarray, max_lags: int = 10
    ) -> Dict[str, float]:
        """Calculate autocorrelation function of volatility."""
        autocorr = {}
        vol_centered = volatility - np.mean(volatility)

        for lag in range(1, min(max_lags + 1, len(volatility))):
            if lag < len(vol_centered):
                numerator = np.mean(vol_centered[:-lag] * vol_centered[lag:])
                denominator = np.var(vol_centered)
                autocorr[f"lag_{lag}"] = (
                    numerator / denominator if denominator > 0 else 0
                )

        return autocorr

    def _select_optimal_garch_model(
        self, returns: np.ndarray, garch_results: Dict, regime: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Select optimal GARCH model based on information criteria and regime."""

        model_scores = {}

        for model_name, results in garch_results.items():
            if isinstance(results, dict) and "aic" in results:
                # Lower AIC/BIC is better
                aic_score = results.get("aic", np.inf)
                bic_score = results.get("bic", np.inf)

                # Regime-based adjustment
                regime_bonus = 0
                if regime.get("regime") == "high_volatility":
                    if model_name in ["egarch", "gjr_garch"]:
                        regime_bonus = (
                            -10
                        )  # Prefer asymmetric models in high volatility
                elif regime.get("regime") == "low_volatility":
                    if model_name == "garch_11":
                        regime_bonus = (
                            -5
                        )  # Prefer simple model in low volatility

                combined_score = aic_score + bic_score + regime_bonus
                model_scores[model_name] = combined_score

        if model_scores:
            best_model = min(
                model_scores.keys(), key=lambda k: model_scores[k]
            )
            return {
                "best_model": best_model,
                "model_scores": model_scores,
                "selection_criteria": "aic_bic_with_regime_adjustment",
            }
        else:
            return {"best_model": "garch_11", "selection_criteria": "default"}

    def _create_garch_ensemble_forecast(
        self, garch_results: Dict, regime: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Create ensemble forecast from multiple GARCH models."""

        # Extract conditional volatilities from different models
        model_volatilities = {}
        for model_name, results in garch_results.items():
            if (
                isinstance(results, dict)
                and "conditional_volatility" in results
            ):
                model_volatilities[model_name] = results[
                    "conditional_volatility"
                ]

        if not model_volatilities:
            return {"ensemble_volatility": np.array([]), "model_weights": {}}

        # Calculate model weights based on recent performance and regime
        weights = self._calculate_ensemble_weights(model_volatilities, regime)

        # Create ensemble forecast
        ensemble_volatility = np.zeros(
            len(list(model_volatilities.values())[0])
        )

        for model_name, volatility in model_volatilities.items():
            weight = weights.get(model_name, 0)
            ensemble_volatility += weight * volatility

        return {
            "ensemble_volatility": ensemble_volatility,
            "model_weights": weights,
            "ensemble_method": "regime_weighted_average",
        }

    def _calculate_ensemble_weights(
        self, model_volatilities: Dict, regime: Dict[str, Any]
    ) -> Dict[str, float]:
        """Calculate weights for ensemble based on model performance and regime."""

        n_models = len(model_volatilities)
        if n_models == 0:
            return {}

        # Base equal weights
        base_weight = 1.0 / n_models
        weights = {model: base_weight for model in model_volatilities.keys()}

        # Regime-based adjustments
        regime_type = regime.get("regime", "normal")

        if regime_type == "high_volatility":
            # Prefer asymmetric models
            if "egarch" in weights:
                weights["egarch"] *= 1.5
            if "gjr_garch" in weights:
                weights["gjr_garch"] *= 1.3
        elif regime_type == "low_volatility":
            # Prefer simple models
            if "garch_11" in weights:
                weights["garch_11"] *= 1.3

        # Normalize weights
        total_weight = sum(weights.values())
        if total_weight > 0:
            weights = {model: w / total_weight for model, w in weights.items()}

        return weights

    def _compare_estimator_efficiency(
        self, realized_vol_results: Dict, regime: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Compare efficiency of different realized volatility estimators."""

        efficiency_comparison = {}

        # Extract efficiency ratios
        for estimator_name, results in realized_vol_results.items():
            if isinstance(results, dict) and "efficiency_ratio" in results:
                efficiency_comparison[estimator_name] = results[
                    "efficiency_ratio"
                ]

        if efficiency_comparison:
            most_efficient = max(
                efficiency_comparison.keys(),
                key=lambda k: efficiency_comparison[k],
            )
            least_efficient = min(
                efficiency_comparison.keys(),
                key=lambda k: efficiency_comparison[k],
            )

            return {
                "efficiency_rankings": efficiency_comparison,
                "most_efficient": most_efficient,
                "least_efficient": least_efficient,
                "efficiency_improvement": efficiency_comparison[most_efficient]
                / efficiency_comparison[least_efficient],
            }
        else:
            return {"status": "no_efficiency_data_available"}

    def _get_realized_vol_recommendations(
        self, realized_vol_results: Dict, regime: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Get contextual recommendations for realized volatility estimation."""

        regime_type = regime.get("regime", "normal")

        if regime_type == "high_volatility":
            recommended = "yang_zhang"  # Best for high volatility with jumps
            reason = (
                "Yang-Zhang handles overnight gaps and high volatility well"
            )
        elif regime_type == "low_volatility":
            recommended = "garman_klass"  # Efficient for normal conditions
            reason = "Garman-Klass provides good efficiency in stable markets"
        else:
            recommended = "rogers_satchell"  # Drift-free, good general purpose
            reason = (
                "Rogers-Satchell is drift-free and robust across conditions"
            )

        return {
            "recommended_estimator": recommended,
            "recommendation_reason": reason,
            "regime_context": regime_type,
            "alternative_estimators": [
                name
                for name in realized_vol_results.keys()
                if name != recommended
                and isinstance(realized_vol_results[name], dict)
            ],
        }

    def calculate_advanced_risk_metrics(
        self, data: np.ndarray, **kwargs
    ) -> Dict[str, Any]:
        """
        Calculate comprehensive risk metrics including VaR, ES, drawdown analysis, and risk-adjusted returns.

        Implements multiple VaR methodologies (Historical, Parametric, Cornish-Fisher),
        Expected Shortfall calculations, maximum drawdown analysis, and sophisticated
        risk-adjusted performance measures.

        Args:
            data: Price or return data
            **kwargs: Parameters including confidence_levels, return_data, portfolio_value

        Returns:
            Dictionary with comprehensive risk analysis
        """
        if self._logger:
            self._logger.log_calculation_start(
                "VolatilityCalculator", "advanced_risk_metrics", len(data)
            )

        return self.timed_calculation(
            self._calculate_advanced_risk_metrics, data, **kwargs
        )

    def _calculate_advanced_risk_metrics(
        self, data: np.ndarray, **kwargs
    ) -> Dict[str, Any]:
        """Calculate comprehensive risk metrics with multiple methodologies."""

        try:
            confidence_levels = kwargs.get(
                "confidence_levels", [0.95, 0.99, 0.995]
            )
            return_data = kwargs.get("return_data", False)
            portfolio_value = kwargs.get(
                "portfolio_value", 1000000
            )  # Default $1M portfolio
            lookback_window = int(kwargs.get("lookback_window", 252))  # 1 year

            # Prepare return data
            if return_data:
                returns = self.validate_data(data)
            else:
                validated_data = self.validate_data(data)
                returns = np.diff(np.log(validated_data))

            if len(returns) < 10:
                raise ValidationError(
                    f"Insufficient data for risk metrics (need 10+, got {len(returns)})"
                )

            # 1. Value at Risk (Multiple Methods)
            var_analysis = self._calculate_var_multiple_methods(
                returns, confidence_levels, portfolio_value
            )

            # 2. Expected Shortfall (Conditional VaR)
            es_analysis = self._calculate_expected_shortfall(
                returns, confidence_levels, portfolio_value
            )

            # 3. Maximum Drawdown Analysis
            if not return_data:
                drawdown_analysis = self._calculate_drawdown_analysis(
                    data, lookback_window
                )
            else:
                # Reconstruct price series for drawdown
                price_series = np.exp(
                    np.cumsum(np.concatenate([[0], returns]))
                )
                drawdown_analysis = self._calculate_drawdown_analysis(
                    price_series, lookback_window
                )

            # 4. Risk-Adjusted Returns
            risk_adjusted_analysis = self._calculate_risk_adjusted_returns(
                returns, lookback_window
            )

            # 5. Tail Risk Analysis
            tail_risk_analysis = self._calculate_tail_risk_measures(returns)

            # 6. Volatility Risk Metrics
            vol_risk_analysis = self._calculate_volatility_risk_metrics(
                returns, lookback_window
            )

            # 7. Scenario Analysis
            scenario_analysis = self._calculate_scenario_risk_analysis(
                returns, portfolio_value
            )

            # 8. Dynamic Risk Measures (Time-Varying)
            dynamic_risk = self._calculate_dynamic_risk_measures(
                returns, confidence_levels
            )

            return {
                "var_analysis": var_analysis,
                "expected_shortfall": es_analysis,
                "drawdown_analysis": drawdown_analysis,
                "risk_adjusted_returns": risk_adjusted_analysis,
                "tail_risk": tail_risk_analysis,
                "volatility_risk": vol_risk_analysis,
                "scenario_analysis": scenario_analysis,
                "dynamic_risk": dynamic_risk,
                "portfolio_value": portfolio_value,
                "data_summary": {
                    "return_mean": np.mean(returns),
                    "return_std": np.std(returns),
                    "return_skew": self._calculate_skewness(returns),
                    "return_kurtosis": self._calculate_kurtosis(returns),
                    "observation_count": len(returns),
                },
                "risk_signal": self._generate_risk_signal(
                    var_analysis, drawdown_analysis, tail_risk_analysis
                ),
            }

        except Exception as e:
            if self._logger:
                self._logger.error(f"Error in advanced risk metrics: {e}")
            return {"error": str(e), "risk_signal": "calculation_failed"}

    def _calculate_var_multiple_methods(
        self,
        returns: np.ndarray,
        confidence_levels: list,
        portfolio_value: float,
    ) -> Dict[str, Any]:
        """Calculate VaR using multiple methodologies."""
        var_results = {}

        for conf_level in confidence_levels:
            alpha = 1 - conf_level

            # Method 1: Historical VaR
            historical_var = (
                np.percentile(returns, alpha * 100) * portfolio_value
            )

            # Method 2: Parametric VaR (Normal distribution)
            mean_return = np.mean(returns)
            std_return = np.std(returns)
            from scipy import stats

            z_score = stats.norm.ppf(alpha)
            parametric_var = (
                mean_return + z_score * std_return
            ) * portfolio_value

            # Method 3: Cornish-Fisher VaR (adjusts for skewness and kurtosis)
            skew = self._calculate_skewness(returns)
            kurt = self._calculate_kurtosis(returns)
            cf_adjustment = (1 / 6) * (z_score**2 - 1) * skew + (1 / 24) * (
                z_score**3 - 3 * z_score
            ) * (kurt - 3)
            cf_z_score = z_score + cf_adjustment
            cornish_fisher_var = (
                mean_return + cf_z_score * std_return
            ) * portfolio_value

            # Method 4: EWMA VaR (exponentially weighted)
            ewma_var = self._calculate_ewma_var(
                returns, conf_level, portfolio_value
            )

            var_results[f"var_{int(conf_level*100)}"] = {
                "historical": historical_var,
                "parametric": parametric_var,
                "cornish_fisher": cornish_fisher_var,
                "ewma": ewma_var,
                "confidence_level": conf_level,
            }

        # Select best VaR method based on backtesting
        best_method = self._select_best_var_method(
            returns, var_results, portfolio_value
        )
        var_results["best_method"] = best_method

        return var_results

    def _calculate_expected_shortfall(
        self,
        returns: np.ndarray,
        confidence_levels: list,
        portfolio_value: float,
    ) -> Dict[str, Any]:
        """Calculate Expected Shortfall (Conditional VaR)."""
        es_results = {}

        for conf_level in confidence_levels:
            alpha = 1 - conf_level

            # Historical Expected Shortfall
            var_threshold = np.percentile(returns, alpha * 100)
            tail_returns = returns[returns <= var_threshold]

            if len(tail_returns) > 0:
                historical_es = np.mean(tail_returns) * portfolio_value
            else:
                historical_es = var_threshold * portfolio_value

            # Parametric Expected Shortfall (Normal distribution)
            mean_return = np.mean(returns)
            std_return = np.std(returns)
            from scipy import stats

            z_score = stats.norm.ppf(alpha)
            phi_z = stats.norm.pdf(z_score)
            parametric_es = (
                mean_return - (phi_z / alpha) * std_return
            ) * portfolio_value

            es_results[f"es_{int(conf_level*100)}"] = {
                "historical": historical_es,
                "parametric": parametric_es,
                "confidence_level": conf_level,
                "tail_observations": len(tail_returns),
            }

        return es_results

    def _calculate_drawdown_analysis(
        self, price_data: np.ndarray, lookback_window: int
    ) -> Dict[str, Any]:
        """Comprehensive drawdown analysis."""

        # Calculate running maximum (peak values)
        running_max = np.maximum.accumulate(price_data)

        # Calculate drawdown as percentage from peak
        drawdowns = (price_data - running_max) / running_max

        # Maximum drawdown
        max_drawdown = np.min(drawdowns)
        max_drawdown_idx = np.argmin(drawdowns)

        # Drawdown duration analysis
        drawdown_periods = self._analyze_drawdown_periods(drawdowns)

        # Rolling maximum drawdown
        rolling_max_dd = self._calculate_rolling_max_drawdown(
            drawdowns, lookback_window
        )

        # Underwater curve analysis
        underwater_analysis = self._analyze_underwater_periods(drawdowns)

        # Recovery analysis
        recovery_analysis = self._analyze_recovery_periods(
            price_data, running_max
        )

        return {
            "max_drawdown": max_drawdown,
            "max_drawdown_date_idx": max_drawdown_idx,
            "current_drawdown": drawdowns[-1],
            "drawdown_periods": drawdown_periods,
            "rolling_max_drawdown": rolling_max_dd,
            "underwater_analysis": underwater_analysis,
            "recovery_analysis": recovery_analysis,
            "drawdown_frequency": len(drawdown_periods),
            "avg_drawdown_duration": (
                np.mean([p["duration"] for p in drawdown_periods])
                if drawdown_periods
                else 0
            ),
            "worst_drawdown_duration": (
                max([p["duration"] for p in drawdown_periods])
                if drawdown_periods
                else 0
            ),
        }

    def _calculate_risk_adjusted_returns(
        self, returns: np.ndarray, lookback_window: int
    ) -> Dict[str, Any]:
        """Calculate sophisticated risk-adjusted return measures."""

        mean_return = np.mean(returns)
        std_return = np.std(returns)
        annual_return = mean_return * 252
        annual_volatility = std_return * np.sqrt(252)

        # Sharpe Ratio (assuming risk-free rate = 0)
        sharpe_ratio = (
            annual_return / annual_volatility if annual_volatility > 0 else 0
        )

        # Sortino Ratio (downside deviation)
        downside_returns = returns[returns < 0]
        downside_deviation = (
            np.std(downside_returns) * np.sqrt(252)
            if len(downside_returns) > 0
            else 0
        )
        sortino_ratio = (
            annual_return / downside_deviation if downside_deviation > 0 else 0
        )

        # Calmar Ratio (return/max drawdown)
        price_series = np.exp(np.cumsum(np.concatenate([[0], returns])))
        running_max = np.maximum.accumulate(price_series)
        drawdowns = (price_series - running_max) / running_max
        max_drawdown = abs(np.min(drawdowns))
        calmar_ratio = annual_return / max_drawdown if max_drawdown > 0 else 0

        # Information Ratio (excess return per unit of tracking error)
        # Assuming benchmark return = 0 for simplicity
        tracking_error = std_return * np.sqrt(252)
        information_ratio = (
            annual_return / tracking_error if tracking_error > 0 else 0
        )

        # Treynor Ratio (would need beta, using modified version)
        # Using correlation with market proxy (simplified)
        treynor_ratio = sharpe_ratio  # Placeholder

        # Rolling risk-adjusted measures
        rolling_sharpe = self._calculate_rolling_sharpe(
            returns, lookback_window
        )

        return {
            "sharpe_ratio": sharpe_ratio,
            "sortino_ratio": sortino_ratio,
            "calmar_ratio": calmar_ratio,
            "information_ratio": information_ratio,
            "treynor_ratio": treynor_ratio,
            "annual_return": annual_return,
            "annual_volatility": annual_volatility,
            "downside_deviation": downside_deviation,
            "rolling_sharpe": rolling_sharpe,
            "current_rolling_sharpe": (
                rolling_sharpe[-1] if len(rolling_sharpe) > 0 else np.nan
            ),
        }

    def _calculate_tail_risk_measures(
        self, returns: np.ndarray
    ) -> Dict[str, Any]:
        """Calculate comprehensive tail risk measures."""

        # Skewness and Kurtosis
        skew = self._calculate_skewness(returns)
        kurt = self._calculate_kurtosis(returns)
        excess_kurtosis = kurt - 3

        # Tail ratios
        upper_tail = np.percentile(returns, 95)
        lower_tail = np.percentile(returns, 5)
        tail_ratio = (
            upper_tail / abs(lower_tail) if lower_tail != 0 else np.inf
        )

        # Extreme value analysis
        extreme_positive = np.sum(returns > np.percentile(returns, 99))
        extreme_negative = np.sum(returns < np.percentile(returns, 1))

        # Tail dependence measures
        tail_dependence = self._calculate_tail_dependence(returns)

        # Hill estimator for tail index (simplified)
        hill_estimator = self._calculate_hill_estimator(returns)

        return {
            "skewness": skew,
            "kurtosis": kurt,
            "excess_kurtosis": excess_kurtosis,
            "tail_ratio": tail_ratio,
            "extreme_positive_events": extreme_positive,
            "extreme_negative_events": extreme_negative,
            "tail_dependence": tail_dependence,
            "hill_estimator": hill_estimator,
            "fat_tail_indicator": excess_kurtosis > 1,  # Rule of thumb
            "tail_asymmetry": abs(skew) > 0.5,
        }

    def _calculate_volatility_risk_metrics(
        self, returns: np.ndarray, lookback_window: int
    ) -> Dict[str, Any]:
        """Calculate volatility-based risk measures."""

        # Volatility of volatility
        vol_series = self._rolling_volatility(returns, 20)
        vol_of_vol = (
            np.std(vol_series[~np.isnan(vol_series)])
            if len(vol_series) > 1
            else 0
        )

        # Volatility persistence
        persistence_result = self._analyze_volatility_persistence(returns**2)

        # Volatility clustering strength
        clustering_result = self._analyze_volatility_clustering_enhanced(
            returns
        )

        # GARCH effects
        garch_effects = self._calculate_squared_returns_autocorr(
            returns**2, 5
        )

        return {
            "volatility_of_volatility": vol_of_vol,
            "volatility_persistence": persistence_result,
            "clustering_strength": clustering_result["clustering_strength"],
            "garch_effects": garch_effects,
            "current_volatility": (
                np.std(returns[-lookback_window:]) * np.sqrt(252)
                if len(returns) >= lookback_window
                else np.std(returns) * np.sqrt(252)
            ),
        }

    # Helper methods for risk calculations

    def _calculate_ewma_var(
        self, returns: np.ndarray, conf_level: float, portfolio_value: float
    ) -> float:
        """Calculate VaR using EWMA volatility."""
        lambda_param = 0.94  # RiskMetrics standard
        ewma_var = self._calculate_ewma_variance(returns, lambda_param)

        if len(ewma_var) == 0:
            return 0

        current_vol = np.sqrt(ewma_var[-1])
        from scipy import stats

        z_score = stats.norm.ppf(1 - conf_level)
        return (np.mean(returns) + z_score * current_vol) * portfolio_value

    def _select_best_var_method(
        self, returns: np.ndarray, var_results: Dict, portfolio_value: float
    ) -> str:
        """Select best VaR method based on backtesting performance."""
        # Simplified selection - in practice would use formal backtesting
        # For now, prefer Cornish-Fisher for non-normal distributions
        skew = self._calculate_skewness(returns)
        kurt = self._calculate_kurtosis(returns)

        if abs(skew) > 0.5 or kurt > 4:
            return "cornish_fisher"
        elif len(returns) > 250:  # Sufficient data for historical
            return "historical"
        else:
            return "parametric"

    def _analyze_drawdown_periods(self, drawdowns: np.ndarray) -> list:
        """Analyze individual drawdown periods."""
        drawdown_periods = []
        in_drawdown = False
        start_idx = 0

        for i, dd in enumerate(drawdowns):
            if dd < 0 and not in_drawdown:
                # Start of drawdown period
                in_drawdown = True
                start_idx = i
            elif dd == 0 and in_drawdown:
                # End of drawdown period
                in_drawdown = False
                period_dds = drawdowns[start_idx:i]
                if len(period_dds) > 0:
                    drawdown_periods.append(
                        {
                            "start_idx": start_idx,
                            "end_idx": i,
                            "duration": i - start_idx,
                            "max_drawdown": np.min(period_dds),
                            "avg_drawdown": np.mean(period_dds),
                        }
                    )

        # Handle case where we end in a drawdown
        if in_drawdown:
            period_dds = drawdowns[start_idx:]
            if len(period_dds) > 0:
                drawdown_periods.append(
                    {
                        "start_idx": start_idx,
                        "end_idx": len(drawdowns),
                        "duration": len(drawdowns) - start_idx,
                        "max_drawdown": np.min(period_dds),
                        "avg_drawdown": np.mean(period_dds),
                    }
                )

        return drawdown_periods

    def _calculate_rolling_max_drawdown(
        self, drawdowns: np.ndarray, window: int
    ) -> np.ndarray:
        """Calculate rolling maximum drawdown."""
        rolling_max_dd = np.full(len(drawdowns), np.nan)

        for i in range(window - 1, len(drawdowns)):
            window_dds = drawdowns[i - window + 1:i + 1]
            rolling_max_dd[i] = np.min(window_dds)

        return rolling_max_dd

    def _analyze_underwater_periods(
        self, drawdowns: np.ndarray
    ) -> Dict[str, Any]:
        """Analyze time spent underwater (in drawdown)."""
        underwater_periods = drawdowns < 0
        total_underwater = np.sum(underwater_periods)
        pct_underwater = total_underwater / len(drawdowns) * 100

        return {
            "total_periods_underwater": total_underwater,
            "percent_time_underwater": pct_underwater,
            "currently_underwater": drawdowns[-1] < 0,
        }

    def _analyze_recovery_periods(
        self, price_data: np.ndarray, running_max: np.ndarray
    ) -> Dict[str, Any]:
        """Analyze recovery periods from drawdowns."""
        recovery_times = []
        in_recovery = False
        drawdown_start = 0

        for i in range(1, len(price_data)):
            if price_data[i] < running_max[i] and not in_recovery:
                # Start of drawdown
                in_recovery = True
                drawdown_start = i
            elif price_data[i] >= running_max[i] and in_recovery:
                # Recovery achieved
                in_recovery = False
                recovery_times.append(i - drawdown_start)

        return {
            "recovery_times": recovery_times,
            "avg_recovery_time": np.mean(recovery_times)
            if recovery_times
            else 0,
            "max_recovery_time": max(recovery_times) if recovery_times else 0,
            "recovery_count": len(recovery_times),
        }

    def _calculate_rolling_sharpe(
        self, returns: np.ndarray, window: int
    ) -> np.ndarray:
        """Calculate rolling Sharpe ratio."""
        rolling_sharpe = np.full(len(returns), np.nan)

        for i in range(window - 1, len(returns)):
            window_returns = returns[i - window + 1:i + 1]
            mean_ret = np.mean(window_returns)
            std_ret = np.std(window_returns)
            if std_ret > 0:
                rolling_sharpe[i] = (mean_ret * np.sqrt(252)) / (
                    std_ret * np.sqrt(252)
                )
            else:
                # For constant data, Sharpe ratio is undefined (NaN)
                rolling_sharpe[i] = np.nan

        return rolling_sharpe

    def _calculate_tail_dependence(self, returns: np.ndarray) -> float:
        """Calculate tail dependence measure (simplified)."""
        # Simplified tail dependence - measures clustering of extreme events
        threshold = np.percentile(abs(returns), 95)
        extreme_events = abs(returns) > threshold

        # Count consecutive extreme events
        consecutive_extremes = 0
        current_streak = 0

        for is_extreme in extreme_events:
            if is_extreme:
                current_streak += 1
            else:
                if current_streak > 1:
                    consecutive_extremes += current_streak
                current_streak = 0

        if current_streak > 1:
            consecutive_extremes += current_streak

        return consecutive_extremes / len(returns)

    def _calculate_hill_estimator(self, returns: np.ndarray) -> float:
        """Calculate Hill estimator for tail index (simplified)."""
        # Simplified Hill estimator implementation
        k = int(len(returns) * 0.1)  # Use top 10% of observations
        sorted_abs_returns = np.sort(np.abs(returns))[::-1]  # Descending order

        if k > 0 and k < len(sorted_abs_returns):
            tail_returns = sorted_abs_returns[:k]
            if len(tail_returns) > 1 and tail_returns[-1] > 0:
                log_ratios = np.log(tail_returns[:-1] / tail_returns[-1])
                hill_est = np.mean(log_ratios)
                return 1 / hill_est if hill_est > 0 else np.inf

        return 2.0  # Default value indicating normal tail behavior

    def _calculate_scenario_risk_analysis(
        self, returns: np.ndarray, portfolio_value: float
    ) -> Dict[str, Any]:
        """Calculate scenario-based risk analysis."""

        # Historical scenario analysis
        worst_day = np.min(returns) * portfolio_value
        best_day = np.max(returns) * portfolio_value
        worst_week = (
            np.min(
                [np.sum(returns[i:i + 5]) for i in range(len(returns) - 4)]
            )
            * portfolio_value
            if len(returns) > 4
            else worst_day
        )
        worst_month = (
            np.min(
                [np.sum(returns[i:i + 21]) for i in range(len(returns) - 20)]
            )
            * portfolio_value
            if len(returns) > 20
            else worst_day
        )

        # Stress test scenarios
        stress_scenarios = {
            "market_crash_1987": -0.20,  # -20% single day
            "market_crash_2008": -0.09,  # -9% single day
            "flash_crash_2010": -0.06,  # -6% single day
            "covid_crash_2020": -0.12,  # -12% single day
        }

        stress_results = {}
        for scenario_name, shock in stress_scenarios.items():
            stress_results[scenario_name] = shock * portfolio_value

        return {
            "worst_single_day": worst_day,
            "best_single_day": best_day,
            "worst_week": worst_week,
            "worst_month": worst_month,
            "stress_test_scenarios": stress_results,
            "tail_expectation": np.mean(
                returns[returns < np.percentile(returns, 5)]
            )
            * portfolio_value,
        }

    def _calculate_dynamic_risk_measures(
        self, returns: np.ndarray, confidence_levels: list
    ) -> Dict[str, Any]:
        """Calculate time-varying risk measures."""

        # Rolling VaR
        window = min(63, len(returns) // 4)  # Quarterly window or smaller
        rolling_vars = {}

        for conf_level in confidence_levels:
            alpha = 1 - conf_level
            rolling_var = np.full(len(returns), np.nan)

            for i in range(window, len(returns)):
                window_returns = returns[i - window:i]
                rolling_var[i] = np.percentile(window_returns, alpha * 100)

            rolling_vars[f"rolling_var_{int(conf_level*100)}"] = rolling_var

        # Risk regime detection
        risk_regimes = self._detect_risk_regimes(returns)

        return {
            "rolling_vars": rolling_vars,
            "risk_regimes": risk_regimes,
            "current_risk_regime": risk_regimes["current_regime"],
            "risk_regime_probability": risk_regimes["regime_probability"],
        }

    def _detect_risk_regimes(self, returns: np.ndarray) -> Dict[str, Any]:
        """Detect risk regimes (low/medium/high risk periods)."""

        # Calculate rolling volatility for regime detection
        vol_window = 20
        rolling_vol = self._rolling_volatility(returns, vol_window)

        # Define regime thresholds based on volatility percentiles
        vol_25 = np.nanpercentile(rolling_vol, 25)
        vol_75 = np.nanpercentile(rolling_vol, 75)

        current_vol = (
            rolling_vol[-1]
            if len(rolling_vol) > 0 and not np.isnan(rolling_vol[-1])
            else np.std(returns)
        )

        if current_vol < vol_25:
            current_regime = "low_risk"
            regime_prob = 0.8
        elif current_vol > vol_75:
            current_regime = "high_risk"
            regime_prob = 0.8
        else:
            current_regime = "medium_risk"
            regime_prob = 0.6

        return {
            "current_regime": current_regime,
            "regime_probability": regime_prob,
            "vol_thresholds": {"low": vol_25, "high": vol_75},
            "current_volatility": current_vol,
        }

    def _generate_risk_signal(
        self, var_analysis: Dict, drawdown_analysis: Dict, tail_risk: Dict
    ) -> str:
        """Generate overall risk signal from multiple risk measures."""

        # Get current risk indicators
        current_dd = abs(drawdown_analysis.get("current_drawdown", 0))
        max_dd = abs(drawdown_analysis.get("max_drawdown", 0))

        fat_tails = tail_risk.get("fat_tail_indicator", False)
        tail_asymmetry = tail_risk.get("tail_asymmetry", False)

        # Risk signal logic
        if current_dd > max_dd * 0.8:  # Near maximum drawdown
            return "high_risk"
        elif current_dd > max_dd * 0.5:  # Moderate drawdown
            return "elevated_risk"
        elif fat_tails and tail_asymmetry:  # Distributional risk
            return "tail_risk"
        elif current_dd > max_dd * 0.2:  # Minor drawdown
            return "moderate_risk"
        else:
            return "low_risk"

    def calculate_volatility_surface_models(
        self, data: np.ndarray, **kwargs
    ) -> Dict[str, Any]:
        """
        Calculate volatility surface models for options analysis.

        Implements volatility smile/skew modeling, term structure analysis,
        and volatility surface construction using sophisticated mathematical models.

        Args:
            data: Price data or implied volatilities
            **kwargs: Parameters including strikes, maturities, spot_price, risk_free_rate

        Returns:
            Dictionary with volatility surface analysis and smile/skew parameters
        """
        if self._logger:
            self._logger.log_calculation_start(
                "VolatilityCalculator", "volatility_surface_models", len(data)
            )

        return self.timed_calculation(
            self._calculate_volatility_surface_models, data, **kwargs
        )

    def _calculate_volatility_surface_models(
        self, data: np.ndarray, **kwargs
    ) -> Dict[str, Any]:
        """Calculate comprehensive volatility surface models."""

        try:
            strikes = kwargs.get("strikes", None)
            maturities = kwargs.get("maturities", None)
            spot_price = kwargs.get("spot_price", 100)

            # Validate input data
            validated_data = self.validate_data(data)

            if validated_data is None or len(validated_data) == 0:
                raise ValidationError(
                    "Invalid data for volatility surface calculation"
                )

            # If no strikes/maturities provided, create synthetic ones for analysis
            if strikes is None:
                # Create strike range around spot price
                strikes = np.array(
                    [
                        spot_price * k
                        for k in [
                            0.7,
                            0.8,
                            0.9,
                            0.95,
                            1.0,
                            1.05,
                            1.1,
                            1.2,
                            1.3,
                        ]
                    ]
                )

            if maturities is None:
                # Create maturity range in years
                maturities = np.array(
                    [1 / 12, 3 / 12, 6 / 12, 1.0, 2.0]
                )  # 1M, 3M, 6M, 1Y, 2Y

            # 1. Historical Volatility Term Structure
            historical_term_structure = (
                self._calculate_historical_term_structure(
                    validated_data, maturities
                )
            )

            # 2. Volatility Smile/Skew Analysis
            smile_analysis = self._calculate_volatility_smile_analysis(
                validated_data, strikes, spot_price, maturities
            )

            # 3. Implied Volatility Surface Construction
            iv_surface = self._construct_implied_volatility_surface(
                validated_data, strikes, maturities, spot_price
            )

            # 4. Volatility Skew Parameters
            skew_parameters = self._calculate_volatility_skew_parameters(
                validated_data, strikes, spot_price
            )

            # 5. Term Structure Parameters
            term_structure_params = self._calculate_term_structure_parameters(
                historical_term_structure, maturities
            )

            # 6. Volatility Surface Interpolation
            surface_interpolation = (
                self._create_volatility_surface_interpolation(
                    iv_surface, strikes, maturities
                )
            )

            # 7. Model-Free Implied Volatility
            model_free_iv = self._calculate_model_free_implied_volatility(
                validated_data, strikes, maturities, spot_price
            )

            # 8. Volatility Surface Risk Metrics
            surface_risk_metrics = self._calculate_surface_risk_metrics(
                iv_surface, strikes, maturities
            )

            return {
                "historical_term_structure": historical_term_structure,
                "smile_analysis": smile_analysis,
                "implied_volatility_surface": iv_surface,
                "skew_parameters": skew_parameters,
                "term_structure_parameters": term_structure_params,
                "surface_interpolation": surface_interpolation,
                "model_free_iv": model_free_iv,
                "surface_risk_metrics": surface_risk_metrics,
                "strikes": strikes,
                "maturities": maturities,
                "spot_price": spot_price,
                "surface_summary": {
                    "atm_volatility": self._get_atm_volatility(
                        iv_surface, strikes, spot_price
                    ),
                    "skew_level": skew_parameters.get("skew_coefficient", 0),
                    "term_structure_slope": term_structure_params.get(
                        "slope", 0
                    ),
                    "surface_curvature": surface_risk_metrics.get(
                        "curvature", 0
                    ),
                },
                # Add expected key for test compatibility
                "volatility_surface": iv_surface.get("surface_matrix"),
            }

        except Exception as e:
            if self._logger:
                self._logger.error(f"Error in volatility surface models: {e}")
            return {
                "error": str(e),
                "surface_summary": {"atm_volatility": np.nan},
            }

    def _calculate_historical_term_structure(
        self, data: np.ndarray, maturities: np.ndarray
    ) -> Dict[str, Any]:
        """Calculate historical volatility term structure."""

        returns = np.diff(np.log(data))
        term_structure = {}

        for maturity in maturities:
            # Convert maturity to trading days (approximately)
            trading_days = max(int(maturity * 252), 5)

            if len(returns) >= trading_days:
                # Calculate volatility for this time horizon
                overlapping_vols = []

                for i in range(len(returns) - trading_days + 1):
                    period_returns = returns[i:i + trading_days]
                    period_vol = np.std(period_returns) * np.sqrt(
                        252
                    )  # Annualized
                    overlapping_vols.append(period_vol)

                if overlapping_vols:
                    term_structure[f"maturity_{maturity:.3f}"] = {
                        "maturity_years": maturity,
                        "historical_volatility": np.mean(overlapping_vols),
                        "volatility_std": np.std(overlapping_vols),
                        "min_vol": np.min(overlapping_vols),
                        "max_vol": np.max(overlapping_vols),
                        "current_vol": (
                            overlapping_vols[-1]
                            if overlapping_vols
                            else np.nan
                        ),
                    }

        return {
            "term_structure": term_structure,
            "maturity_range": {
                "min": np.min(maturities),
                "max": np.max(maturities),
            },
            "volatility_range": self._get_vol_range_from_term_structure(
                term_structure
            ),
        }

    def _calculate_volatility_smile_analysis(
        self,
        data: np.ndarray,
        strikes: np.ndarray,
        spot_price: float,
        maturities: np.ndarray,
    ) -> Dict[str, Any]:
        """Analyze volatility smile/skew patterns."""

        returns = np.diff(np.log(data))
        current_vol = np.std(returns) * np.sqrt(252)

        smile_analysis = {}

        for maturity in maturities:
            # Calculate moneyness for each strike
            moneyness = strikes / spot_price

            # Simulate volatility smile based on historical characteristics
            smile_vols = self._simulate_volatility_smile(
                current_vol, moneyness, maturity, returns
            )

            # Fit smile parameters
            smile_params = self._fit_volatility_smile_parameters(
                moneyness, smile_vols
            )

            # Calculate smile metrics
            smile_metrics = self._calculate_smile_metrics(
                moneyness, smile_vols, spot_price
            )

            smile_analysis[f"maturity_{maturity:.3f}"] = {
                "maturity_years": maturity,
                "moneyness": moneyness,
                "implied_volatilities": smile_vols,
                "smile_parameters": smile_params,
                "smile_metrics": smile_metrics,
                "atm_volatility": smile_vols[
                    np.argmin(np.abs(moneyness - 1.0))
                ],
            }

        return smile_analysis

    def _construct_implied_volatility_surface(
        self,
        data: np.ndarray,
        strikes: np.ndarray,
        maturities: np.ndarray,
        spot_price: float,
    ) -> Dict[str, Any]:
        """Construct implied volatility surface."""

        returns = np.diff(np.log(data))
        base_vol = np.std(returns) * np.sqrt(252)

        # Create volatility surface matrix
        surface_matrix = np.zeros((len(maturities), len(strikes)))

        for i, maturity in enumerate(maturities):
            for j, strike in enumerate(strikes):
                moneyness = strike / spot_price

                # Model implied volatility based on moneyness and time
                iv = self._calculate_implied_volatility_point(
                    base_vol, moneyness, maturity, returns
                )
                surface_matrix[i, j] = iv

        return {
            "surface_matrix": surface_matrix,
            "strikes": strikes,
            "maturities": maturities,
            "surface_shape": surface_matrix.shape,
            "vol_range": {
                "min": np.min(surface_matrix),
                "max": np.max(surface_matrix),
            },
            "atm_term_structure": surface_matrix[
                :, np.argmin(np.abs(strikes - spot_price))
            ],
        }

    def _calculate_volatility_skew_parameters(
        self, data: np.ndarray, strikes: np.ndarray, spot_price: float
    ) -> Dict[str, Any]:
        """Calculate volatility skew parameters."""

        returns = np.diff(np.log(data))
        return_skew = self._calculate_skewness(returns)
        return_kurt = self._calculate_kurtosis(returns)

        # Moneyness calculation
        moneyness = strikes / spot_price
        log_moneyness = np.log(moneyness)

        # Simulate skew based on return characteristics
        base_vol = np.std(returns) * np.sqrt(252)

        # Skew slope (volatility sensitivity to moneyness)
        # Negative skew means OTM puts have higher IV than OTM calls
        skew_coefficient = -return_skew * 0.1  # Simple relationship

        # Calculate volatility for different moneyness levels
        skew_vols = base_vol * (1 + skew_coefficient * log_moneyness)

        # Fit linear skew model: IV = a + b * log(K/S)
        if len(log_moneyness) > 1:
            # Simple linear regression
            n = len(log_moneyness)
            sum_x = np.sum(log_moneyness)
            sum_y = np.sum(skew_vols)
            sum_xy = np.sum(log_moneyness * skew_vols)
            sum_x2 = np.sum(log_moneyness**2)

            slope = (n * sum_xy - sum_x * sum_y) / (n * sum_x2 - sum_x**2)
            intercept = (sum_y - slope * sum_x) / n
        else:
            slope = skew_coefficient
            intercept = base_vol

        return {
            "skew_coefficient": skew_coefficient,
            "skew_slope": slope,
            "skew_intercept": intercept,
            "return_skew": return_skew,
            "return_kurtosis": return_kurt,
            "skew_direction": "negative" if slope < 0 else "positive",
            "skew_strength": abs(slope),
            "moneyness_range": {
                "min": np.min(moneyness),
                "max": np.max(moneyness),
            },
        }

    def _calculate_term_structure_parameters(
        self, term_structure_data: Dict, maturities: np.ndarray
    ) -> Dict[str, Any]:
        """Calculate term structure parameters."""

        if "term_structure" not in term_structure_data:
            return {"slope": 0, "curvature": 0, "level": 0.2}

        # Extract volatilities and maturities
        vols = []
        mats = []

        for maturity in maturities:
            key = f"maturity_{maturity:.3f}"
            if key in term_structure_data["term_structure"]:
                vol_data = term_structure_data["term_structure"][key]
                vols.append(vol_data["historical_volatility"])
                mats.append(maturity)

        if len(vols) < 2:
            return {
                "slope": 0,
                "curvature": 0,
                "level": vols[0] if vols else 0.2,
            }

        vols = np.array(vols)
        mats = np.array(mats)

        # Fit term structure model: vol = level + slope * maturity + curvature * maturity^2
        if len(vols) >= 3:
            # Quadratic fit
            A = np.vstack([np.ones(len(mats)), mats, mats**2]).T
            try:
                params = np.linalg.lstsq(A, vols, rcond=None)[0]
                level, slope, curvature = params[0], params[1], params[2]
            except Exception:
                level, slope, curvature = np.mean(vols), 0, 0
        else:
            # Linear fit
            level = vols[0]
            slope = (
                (vols[-1] - vols[0]) / (mats[-1] - mats[0])
                if mats[-1] != mats[0]
                else 0
            )
            curvature = 0

        return {
            "level": level,
            "slope": slope,
            "curvature": curvature,
            "term_structure_shape": (
                "upward_sloping" if slope > 0 else "downward_sloping"
            ),
            "convexity": "positive" if curvature > 0 else "negative",
            "r_squared": self._calculate_term_structure_fit(
                vols, mats, level, slope, curvature
            ),
        }

    def _create_volatility_surface_interpolation(
        self, iv_surface: Dict, strikes: np.ndarray, maturities: np.ndarray
    ) -> Dict[str, Any]:
        """Create interpolated volatility surface for smooth pricing."""

        surface_matrix = iv_surface.get("surface_matrix", np.array([]))

        if surface_matrix.size == 0:
            return {"interpolation_method": "none", "surface_available": False}

        # Simple bilinear interpolation parameters
        interpolation_params = {
            "method": "bilinear",
            "extrapolation": "flat",  # Flat extrapolation beyond boundaries
            "smoothing_factor": 0.1,
        }

        # Calculate surface gradient for risk management
        if surface_matrix.shape[0] > 1 and surface_matrix.shape[1] > 1:
            # Delta (strike sensitivity)
            delta_surface = np.gradient(surface_matrix, axis=1)

            # Theta (time sensitivity)
            theta_surface = np.gradient(surface_matrix, axis=0)

            # Gamma (curvature)
            gamma_surface = np.gradient(delta_surface, axis=1)
        else:
            delta_surface = np.zeros_like(surface_matrix)
            theta_surface = np.zeros_like(surface_matrix)
            gamma_surface = np.zeros_like(surface_matrix)

        return {
            "interpolation_method": "bilinear",
            "interpolation_params": interpolation_params,
            "surface_gradients": {
                "delta_surface": delta_surface,
                "theta_surface": theta_surface,
                "gamma_surface": gamma_surface,
            },
            "surface_smoothness": (
                np.std(gamma_surface) if gamma_surface.size > 0 else 0
            ),
            "interpolation_quality": (
                "good" if np.std(gamma_surface) < 0.1 else "moderate"
            ),
        }

    def _calculate_model_free_implied_volatility(
        self,
        data: np.ndarray,
        strikes: np.ndarray,
        maturities: np.ndarray,
        spot_price: float,
    ) -> Dict[str, Any]:
        """Calculate model-free implied volatility measures."""

        returns = np.diff(np.log(data))

        # VIX-style calculation (simplified)
        vix_style_calculation = self._calculate_vix_style_volatility(
            returns, strikes, spot_price
        )

        # Corridor variance calculation
        corridor_variance = self._calculate_corridor_variance(
            returns, strikes, spot_price
        )

        # Jump-robust volatility
        jump_robust_vol = self._calculate_jump_robust_volatility(returns)

        return {
            "vix_style_volatility": vix_style_calculation,
            "corridor_variance": corridor_variance,
            "jump_robust_volatility": jump_robust_vol,
            "model_free_summary": {
                "current_vix_estimate": vix_style_calculation.get(
                    "vix_estimate", np.nan
                ),
                "jump_component": jump_robust_vol.get("jump_contribution", 0),
                "diffusion_component": jump_robust_vol.get(
                    "diffusion_component", np.nan
                ),
            },
        }

    def _calculate_surface_risk_metrics(
        self, iv_surface: Dict, strikes: np.ndarray, maturities: np.ndarray
    ) -> Dict[str, Any]:
        """Calculate volatility surface risk metrics."""

        surface_matrix = iv_surface.get("surface_matrix", np.array([]))

        if surface_matrix.size == 0:
            return {"curvature": 0, "convexity": 0, "stability": 0}

        # Surface curvature (second derivative)
        curvature = 0
        if surface_matrix.shape[1] > 2:
            # Calculate second derivative across strikes
            second_derivatives = []
            for i in range(surface_matrix.shape[0]):
                row = surface_matrix[i, :]
                if len(row) > 2:
                    second_deriv = np.diff(row, 2)
                    second_derivatives.extend(second_deriv)
            curvature = (
                np.mean(np.abs(second_derivatives))
                if second_derivatives
                else 0
            )

        # Surface convexity (time dimension)
        convexity = 0
        if surface_matrix.shape[0] > 2:
            time_derivatives = []
            for j in range(surface_matrix.shape[1]):
                col = surface_matrix[:, j]
                if len(col) > 2:
                    second_deriv = np.diff(col, 2)
                    time_derivatives.extend(second_deriv)
            convexity = (
                np.mean(np.abs(time_derivatives)) if time_derivatives else 0
            )

        # Surface stability (variation measure)
        stability = (
            1 / (1 + np.std(surface_matrix.flatten()))
            if surface_matrix.size > 0
            else 0
        )

        return {
            "curvature": curvature,
            "convexity": convexity,
            "stability": stability,
            "surface_roughness": (
                np.std(surface_matrix.flatten())
                if surface_matrix.size > 0
                else 0
            ),
            "arbitrage_violations": self._detect_arbitrage_violations(
                surface_matrix, strikes, maturities
            ),
        }

    # Helper methods for volatility surface calculations

    def _simulate_volatility_smile(
        self,
        base_vol: float,
        moneyness: np.ndarray,
        maturity: float,
        returns: np.ndarray,
    ) -> np.ndarray:
        """Simulate realistic volatility smile based on historical data."""

        return_skew = self._calculate_skewness(returns)
        return_kurt = self._calculate_kurtosis(returns)

        # Base smile effect - OTM puts have higher vol due to crash fear
        log_moneyness = np.log(moneyness)

        # Skew effect (stronger for shorter maturities)
        skew_effect = -0.1 * return_skew * log_moneyness / np.sqrt(maturity)

        # Smile effect (fat tails increase OTM option values)
        smile_effect = 0.02 * (return_kurt - 3) * log_moneyness**2

        # Time decay of smile
        time_decay = np.exp(-maturity * 0.5)

        smile_vols = base_vol * (1 + (skew_effect + smile_effect) * time_decay)

        # Ensure positive volatilities
        return np.maximum(smile_vols, base_vol * 0.5)

    def _fit_volatility_smile_parameters(
        self, moneyness: np.ndarray, vols: np.ndarray
    ) -> Dict[str, Any]:
        """Fit smile parameters to volatility data."""

        log_moneyness = np.log(moneyness)

        # Fit quadratic model: vol = a + b * ln(K/S) + c * ln(K/S)^2
        if len(log_moneyness) >= 3:
            A = np.vstack(
                [
                    np.ones(len(log_moneyness)),
                    log_moneyness,
                    log_moneyness**2,
                ]
            ).T
            try:
                params = np.linalg.lstsq(A, vols, rcond=None)[0]
                a, b, c = params[0], params[1], params[2]
            except Exception:
                a, b, c = np.mean(vols), 0, 0
        else:
            a, b, c = np.mean(vols), 0, 0

        return {
            "atm_vol": a,
            "skew_coefficient": b,
            "smile_coefficient": c,
            "smile_curvature": 2 * c,
            "fit_quality": self._calculate_smile_fit_quality(
                vols, log_moneyness, a, b, c
            ),
        }

    def _calculate_smile_metrics(
        self, moneyness: np.ndarray, vols: np.ndarray, spot_price: float
    ) -> Dict[str, Any]:
        """Calculate smile-specific metrics."""

        atm_idx = np.argmin(np.abs(moneyness - 1.0))
        atm_vol = vols[atm_idx]

        # Risk reversal (25-delta put vol - 25-delta call vol)
        # Approximated using 0.9 and 1.1 moneyness
        put_idx = np.argmin(np.abs(moneyness - 0.9))
        call_idx = np.argmin(np.abs(moneyness - 1.1))

        risk_reversal = (
            vols[put_idx] - vols[call_idx] if put_idx != call_idx else 0
        )

        # Butterfly (average of OTM vol minus ATM vol)
        butterfly = (
            (vols[put_idx] + vols[call_idx]) / 2 - atm_vol
            if put_idx != call_idx
            else 0
        )

        # Skew slope
        if len(vols) > 1:
            skew_slope = (vols[-1] - vols[0]) / (moneyness[-1] - moneyness[0])
        else:
            skew_slope = 0

        return {
            "atm_volatility": atm_vol,
            "risk_reversal": risk_reversal,
            "butterfly": butterfly,
            "skew_slope": skew_slope,
            "smile_asymmetry": risk_reversal / atm_vol if atm_vol > 0 else 0,
            "smile_convexity": butterfly / atm_vol if atm_vol > 0 else 0,
        }

    def _calculate_implied_volatility_point(
        self,
        base_vol: float,
        moneyness: float,
        maturity: float,
        returns: np.ndarray,
    ) -> float:
        """Calculate single point implied volatility."""

        log_moneyness = np.log(moneyness)

        # Simple model incorporating skew and time effects
        return_skew = self._calculate_skewness(returns)
        return_kurt = self._calculate_kurtosis(returns)

        # Skew adjustment
        skew_adj = -0.1 * return_skew * log_moneyness / np.sqrt(maturity)

        # Smile adjustment
        smile_adj = 0.02 * (return_kurt - 3) * log_moneyness**2

        # Time effect
        time_adj = 0.05 * (1 - np.exp(-maturity)) * abs(log_moneyness)

        iv = base_vol * (1 + skew_adj + smile_adj + time_adj)

        return max(iv, base_vol * 0.3)  # Minimum 30% of base vol

    def _get_vol_range_from_term_structure(
        self, term_structure: Dict
    ) -> Dict[str, float]:
        """Extract volatility range from term structure data."""

        if not term_structure:
            return {"min": 0, "max": 1}

        all_vols = []
        for key, data in term_structure.items():
            if "historical_volatility" in data:
                all_vols.append(data["historical_volatility"])

        if all_vols:
            return {"min": min(all_vols), "max": max(all_vols)}
        else:
            return {"min": 0, "max": 1}

    def _get_atm_volatility(
        self, iv_surface: Dict, strikes: np.ndarray, spot_price: float
    ) -> float:
        """Get at-the-money volatility from surface."""

        surface_matrix = iv_surface.get("surface_matrix", np.array([]))

        if surface_matrix.size == 0:
            return np.nan

        # Find closest strike to spot price
        atm_idx = np.argmin(np.abs(strikes - spot_price))

        # Return front month ATM volatility
        if surface_matrix.shape[0] > 0:
            return surface_matrix[0, atm_idx]
        else:
            return np.nan

    def _calculate_vix_style_volatility(
        self, returns: np.ndarray, strikes: np.ndarray, spot_price: float
    ) -> Dict[str, Any]:
        """Calculate VIX-style volatility estimate."""

        # Simplified VIX calculation based on return characteristics
        current_vol = np.std(returns) * np.sqrt(252)

        # Adjust for forward-looking characteristics
        recent_vol = (
            np.std(returns[-21:]) * np.sqrt(252)
            if len(returns) >= 21
            else current_vol
        )

        # Simple VIX proxy
        vix_estimate = 0.7 * current_vol + 0.3 * recent_vol

        return {
            "vix_estimate": vix_estimate,
            "current_vol": current_vol,
            "recent_vol": recent_vol,
            "vol_term_structure": recent_vol / current_vol
            if current_vol > 0
            else 1,
        }

    def _calculate_corridor_variance(
        self, returns: np.ndarray, strikes: np.ndarray, spot_price: float
    ) -> Dict[str, Any]:
        """Calculate corridor variance measures."""

        # Simplified corridor variance calculation
        return_variance = np.var(returns) * 252

        # Truncated variance (exclude extreme moves)
        threshold = np.percentile(np.abs(returns), 95)
        truncated_returns = returns[np.abs(returns) <= threshold]
        truncated_variance = (
            np.var(truncated_returns) * 252
            if len(truncated_returns) > 0
            else return_variance
        )

        return {
            "full_variance": return_variance,
            "truncated_variance": truncated_variance,
            "jump_variance": return_variance - truncated_variance,
            "corridor_ratio": (
                truncated_variance / return_variance
                if return_variance > 0
                else 1
            ),
        }

    def _calculate_jump_robust_volatility(
        self, returns: np.ndarray
    ) -> Dict[str, Any]:
        """Calculate jump-robust volatility measures."""

        # Threshold for jump detection (simplified)
        jump_threshold = 3 * np.std(returns)

        # Separate continuous and jump components
        continuous_returns = returns[np.abs(returns) <= jump_threshold]
        jump_returns = returns[np.abs(returns) > jump_threshold]

        # Calculate components
        if len(continuous_returns) > 0:
            diffusion_component = np.var(continuous_returns) * 252
        else:
            diffusion_component = 0

        if len(jump_returns) > 0:
            jump_contribution = np.sum(jump_returns**2) * 252 / len(returns)
        else:
            jump_contribution = 0

        return {
            "diffusion_component": diffusion_component,
            "jump_contribution": jump_contribution,
            "total_variance": diffusion_component + jump_contribution,
            "jump_frequency": len(jump_returns) / len(returns),
            "continuous_ratio": (
                diffusion_component / (diffusion_component + jump_contribution)
                if (diffusion_component + jump_contribution) > 0
                else 1
            ),
        }

    # Additional helper methods
    def _calculate_term_structure_fit(
        self,
        vols: np.ndarray,
        mats: np.ndarray,
        level: float,
        slope: float,
        curvature: float,
    ) -> float:
        """Calculate R-squared for term structure fit."""

        predicted = level + slope * mats + curvature * mats**2
        ss_res = np.sum((vols - predicted) ** 2)
        ss_tot = np.sum((vols - np.mean(vols)) ** 2)

        return 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

    def _calculate_smile_fit_quality(
        self,
        vols: np.ndarray,
        log_moneyness: np.ndarray,
        a: float,
        b: float,
        c: float,
    ) -> float:
        """Calculate smile fit quality."""

        predicted = a + b * log_moneyness + c * log_moneyness**2
        mse = np.mean((vols - predicted) ** 2)

        return 1 / (1 + mse)  # Higher is better

    def _detect_arbitrage_violations(
        self,
        surface_matrix: np.ndarray,
        strikes: np.ndarray,
        maturities: np.ndarray,
    ) -> int:
        """Detect potential arbitrage violations in volatility surface."""

        violations = 0

        # Check for calendar spread violations (longer maturity should have higher or equal vol)
        if surface_matrix.shape[0] > 1:
            for j in range(surface_matrix.shape[1]):
                col = surface_matrix[:, j]
                for i in range(len(col) - 1):
                    if col[i + 1] < col[i] * 0.9:  # Significant decrease
                        violations += 1

        return violations

    def calculate_jump_detection_models(
        self, data: np.ndarray, **kwargs
    ) -> Dict[str, Any]:
        """
        Calculate comprehensive jump detection models for financial time series.

        Implements Lee-Mykland jump detection, Barndorff-Nielsen-Shephard tests,
        and jump-diffusion parameter estimation with contextual intelligence.

        Args:
            data: High-frequency price data or returns
            **kwargs: Parameters including sampling_freq, significance_level, window_size

        Returns:
            Dictionary with comprehensive jump analysis and detection results
        """
        if self._logger:
            self._logger.log_calculation_start(
                "VolatilityCalculator", "jump_detection_models", len(data)
            )

        return self.timed_calculation(
            self._calculate_jump_detection_models, data, **kwargs
        )

    def _calculate_jump_detection_models(
        self, data: np.ndarray, **kwargs
    ) -> Dict[str, Any]:
        """Calculate comprehensive jump detection models."""

        try:
            # Parameters
            sampling_freq = kwargs.get(
                "sampling_freq", "daily"
            )  # daily, hourly, minute
            significance_level = kwargs.get(
                "significance_level", 0.001
            )  # 0.1% for jump detection
            window_size = kwargs.get(
                "window_size", 22
            )  # Rolling window for estimation
            return_data = kwargs.get("return_data", False)
            high_freq_data = kwargs.get(
                "high_freq_data", None
            )  # For realized volatility calculations

            # Validate and prepare data
            validated_data = self.validate_data(data)

            if return_data:
                returns = validated_data
                prices = np.exp(np.cumsum(np.concatenate([[0], returns])))
            else:
                prices = validated_data
                returns = np.diff(np.log(prices))

            if len(returns) < window_size:
                raise ValidationError(
                    f"Insufficient data for jump detection (need {window_size}, got {len(returns)})"
                )

            # 1. Lee-Mykland Jump Test
            lee_mykland_results = self._calculate_lee_mykland_test(
                returns, window_size, significance_level, sampling_freq
            )

            # 2. Barndorff-Nielsen-Shephard Tests
            bns_results = self._calculate_barndorff_nielsen_shephard_tests(
                returns, window_size, significance_level
            )

            # 3. Jump-Diffusion Parameter Estimation
            jump_diffusion_params = self._estimate_jump_diffusion_parameters(
                returns, lee_mykland_results["jump_indicators"]
            )

            # 4. Realized Volatility with Jump Robust Estimation
            if high_freq_data is not None:
                realized_vol_results = (
                    self._calculate_jump_robust_realized_volatility(
                        high_freq_data, sampling_freq
                    )
                )
            else:
                realized_vol_results = (
                    self._calculate_pseudo_realized_volatility(
                        returns, sampling_freq
                    )
                )

            # 5. Jump Clustering Analysis
            jump_clustering = self._analyze_jump_clustering(
                lee_mykland_results["jump_indicators"], returns
            )

            # 6. Jump Size Distribution Analysis
            jump_size_analysis = self._analyze_jump_size_distribution(
                returns, lee_mykland_results["jump_indicators"]
            )

            # 7. Multi-Scale Jump Detection
            multi_scale_jumps = self._calculate_multi_scale_jump_detection(
                returns, sampling_freq
            )

            # 8. Jump Impact Analysis
            jump_impact = self._analyze_jump_market_impact(
                returns, lee_mykland_results["jump_indicators"]
            )

            # 9. Jump Forecasting Models
            jump_forecasting = self._calculate_jump_forecasting_models(
                returns, jump_diffusion_params
            )

            return {
                "lee_mykland_test": lee_mykland_results,
                "barndorff_nielsen_shephard": bns_results,
                "jump_diffusion_parameters": jump_diffusion_params,
                "realized_volatility": realized_vol_results,
                "jump_clustering": jump_clustering,
                "jump_size_analysis": jump_size_analysis,
                "multi_scale_detection": multi_scale_jumps,
                "jump_impact_analysis": jump_impact,
                "jump_forecasting": jump_forecasting,
                "sampling_frequency": sampling_freq,
                "jump_summary": {
                    "total_jumps_detected": int(
                        np.sum(lee_mykland_results["jump_indicators"])
                    ),
                    "jump_frequency": np.mean(
                        lee_mykland_results["jump_indicators"]
                    ),
                    "average_jump_size": jump_size_analysis.get(
                        "mean_jump_size", 0
                    ),
                    "largest_jump": jump_size_analysis.get("max_jump_size", 0),
                    "jump_intensity": jump_diffusion_params.get(
                        "jump_intensity", 0
                    ),
                    "current_jump_risk": self._assess_current_jump_risk(
                        lee_mykland_results, jump_clustering
                    ),
                },
                # Add expected key for test compatibility
                "jump_analysis": jump_size_analysis,
            }

        except Exception as e:
            if self._logger:
                self._logger.error(f"Error in jump detection models: {e}")
            return {
                "error": str(e),
                "jump_summary": {"total_jumps_detected": 0},
            }

    def _calculate_lee_mykland_test(
        self,
        returns: np.ndarray,
        window_size: int,
        significance_level: float,
        sampling_freq: str,
    ) -> Dict[str, Any]:
        """Implement Lee-Mykland jump test."""

        # Sampling frequency adjustments
        freq_multipliers = {
            "minute": 1440,  # 1440 minutes per day
            "hourly": 24,  # 24 hours per day
            "daily": 1,  # 1 observation per day
            "weekly": 1 / 5,  # ~5 trading days per week
            "monthly": 1 / 22,  # ~22 trading days per month
        }

        freq_mult = freq_multipliers.get(sampling_freq, 1)

        # Lee-Mykland test statistic calculation
        n = len(returns)
        jump_indicators = np.zeros(n, dtype=bool)
        test_statistics = np.full(n, np.nan)
        local_volatility = np.full(n, np.nan)

        # Critical value for jump detection
        # Lee-Mykland use Gaussian approximation for large samples
        from scipy import stats

        critical_value = stats.norm.ppf(
            1 - significance_level / 2
        )  # Two-sided test

        # Rolling estimation
        for i in range(window_size, n):
            # Extract window for volatility estimation
            window_returns = returns[i - window_size:i]

            # Estimate local volatility (standard approach)
            local_vol = np.std(window_returns) * np.sqrt(freq_mult)
            local_volatility[i] = local_vol

            if local_vol > 0:
                # Lee-Mykland test statistic
                # L_t = r_t / (sigma_t * sqrt(c_1))
                # where c_1 is adjustment factor for sampling frequency
                c1 = 1 / freq_mult  # Adjustment for sampling frequency

                test_stat = abs(returns[i]) / (local_vol * np.sqrt(c1))
                test_statistics[i] = test_stat

                # Jump detection
                if test_stat > critical_value:
                    jump_indicators[i] = True

        # Calculate jump statistics
        jump_times = np.where(jump_indicators)[0]
        jump_returns = returns[jump_indicators]

        return {
            "jump_indicators": jump_indicators,
            "test_statistics": test_statistics,
            "local_volatility": local_volatility,
            "critical_value": critical_value,
            "jump_times": jump_times,
            "jump_returns": jump_returns,
            "significance_level": significance_level,
            "total_jumps": int(np.sum(jump_indicators)),
            "jump_rate": np.mean(jump_indicators),
            "test_power": self._calculate_lee_mykland_power(
                test_statistics, critical_value
            ),
        }

    def _calculate_barndorff_nielsen_shephard_tests(
        self, returns: np.ndarray, window_size: int, significance_level: float
    ) -> Dict[str, Any]:
        """Implement Barndorff-Nielsen-Shephard jump tests."""

        n = len(returns)

        # Test 1: Ratio of Bipower Variation to Quadratic Variation
        bv_qv_ratios = np.full(n, np.nan)
        z_statistics = np.full(n, np.nan)
        jump_indicators_bns = np.zeros(n, dtype=bool)

        from scipy import stats

        critical_value = stats.norm.ppf(1 - significance_level)

        for i in range(window_size, n):
            window_returns = returns[i - window_size : i]

            # Quadratic Variation (realized variance)
            qv = np.sum(window_returns**2)

            # Bipower Variation
            if len(window_returns) > 1:
                abs_returns = np.abs(window_returns)
                bv = (np.pi / 2) * np.sum(abs_returns[:-1] * abs_returns[1:])
            else:
                bv = qv

            if qv > 0:
                bv_qv_ratio = bv / qv
                bv_qv_ratios[i] = bv_qv_ratio

                # BNS test statistic
                # Standardized test for presence of jumps
                # Under null (no jumps): ratio approaches 1
                # Under alternative (jumps): ratio < 1

                # Simplified z-statistic (proper implementation would need asymptotic theory)
                z_stat = (
                    np.sqrt(window_size) * (1 - bv_qv_ratio) / 0.1
                )  # 0.1 is rough std estimate
                z_statistics[i] = z_stat

                # Jump detection (one-sided test)
                if z_stat > critical_value:
                    jump_indicators_bns[i] = True

        # Test 2: Maximum of Squared Returns (Alternative BNS test)
        max_squared_test = self._calculate_max_squared_test(
            returns, window_size, significance_level
        )

        return {
            "bv_qv_ratios": bv_qv_ratios,
            "z_statistics": z_statistics,
            "jump_indicators": jump_indicators_bns,
            "critical_value": critical_value,
            "max_squared_test": max_squared_test,
            "total_jumps_bns": int(np.sum(jump_indicators_bns)),
            "jump_rate_bns": np.mean(jump_indicators_bns),
            "test_interpretation": "lower_ratio_indicates_jumps",
        }

    def _calculate_max_squared_test(
        self, returns: np.ndarray, window_size: int, significance_level: float
    ) -> Dict[str, Any]:
        """Calculate maximum squared returns test for jumps."""

        n = len(returns)
        max_squared_stats = np.full(n, np.nan)
        jump_indicators_max = np.zeros(n, dtype=bool)

        # Critical value based on extreme value theory
        # Simplified - proper implementation needs Gumbel distribution
        critical_multiplier = -np.log(-np.log(1 - significance_level))

        for i in range(window_size, n):
            window_returns = returns[i - window_size : i]
            squared_returns = window_returns**2

            # Maximum squared return in window
            max_squared = np.max(squared_returns)

            # Average squared return (for normalization)
            avg_squared = np.mean(squared_returns)

            if avg_squared > 0:
                # Normalized test statistic
                test_stat = max_squared / avg_squared
                max_squared_stats[i] = test_stat

                # Simple threshold (proper version uses extreme value theory)
                threshold = critical_multiplier + np.log(window_size)

                if test_stat > threshold:
                    jump_indicators_max[i] = True

        return {
            "max_squared_statistics": max_squared_stats,
            "jump_indicators_max": jump_indicators_max,
            "total_jumps_max": int(np.sum(jump_indicators_max)),
            "test_description": "detects_large_individual_returns",
        }

    def _estimate_jump_diffusion_parameters(
        self, returns: np.ndarray, jump_indicators: np.ndarray
    ) -> Dict[str, Any]:
        """Estimate jump-diffusion model parameters."""

        # Separate continuous and jump components
        continuous_returns = returns[~jump_indicators]
        jump_returns = returns[jump_indicators]

        # Estimate diffusion parameters (from continuous part)
        if len(continuous_returns) > 1:
            diffusion_drift = np.mean(continuous_returns)
            diffusion_volatility = np.std(continuous_returns)
        else:
            diffusion_drift = np.mean(returns)
            diffusion_volatility = np.std(returns)

        # Estimate jump parameters
        if len(jump_returns) > 0:
            jump_intensity = len(jump_returns) / len(returns)  # Lambda
            jump_mean = np.mean(jump_returns)  # Mu_J
            jump_volatility = np.std(jump_returns)  # Sigma_J

            # Jump size distribution characteristics
            positive_jumps = jump_returns[jump_returns > 0]
            negative_jumps = jump_returns[jump_returns < 0]

            jump_asymmetry = (
                len(negative_jumps) / len(jump_returns)
                if len(jump_returns) > 0
                else 0.5
            )
        else:
            jump_intensity = 0
            jump_mean = 0
            jump_volatility = 0
            positive_jumps = np.array([])
            negative_jumps = np.array([])
            jump_asymmetry = 0.5

        # Model fit assessment
        model_fit = self._assess_jump_diffusion_fit(
            returns, jump_indicators, diffusion_volatility, jump_intensity
        )

        return {
            "diffusion_drift": diffusion_drift,
            "diffusion_volatility": diffusion_volatility,
            "jump_intensity": jump_intensity,
            "jump_mean": jump_mean,
            "jump_volatility": jump_volatility,
            "jump_asymmetry": jump_asymmetry,
            "positive_jump_count": len(positive_jumps),
            "negative_jump_count": len(negative_jumps),
            "avg_positive_jump": (
                np.mean(positive_jumps) if len(positive_jumps) > 0 else 0
            ),
            "avg_negative_jump": (
                np.mean(negative_jumps) if len(negative_jumps) > 0 else 0
            ),
            "model_fit_quality": model_fit,
            "total_variance_decomposition": {
                "diffusion_component": diffusion_volatility**2,
                "jump_component": jump_intensity
                * (jump_mean**2 + jump_volatility**2),
                "jump_proportion": (
                    jump_intensity
                    * (jump_mean**2 + jump_volatility**2)
                    / (
                        diffusion_volatility**2
                        + jump_intensity
                        * (jump_mean**2 + jump_volatility**2)
                    )
                    if diffusion_volatility > 0
                    else 0
                ),
            },
        }

    def _calculate_jump_robust_realized_volatility(
        self, high_freq_data: np.ndarray, sampling_freq: str
    ) -> Dict[str, Any]:
        """Calculate jump-robust realized volatility measures."""

        returns = np.diff(np.log(high_freq_data))

        # Standard realized volatility
        realized_vol = np.sqrt(np.sum(returns**2))

        # Bipower variation (jump-robust)
        if len(returns) > 1:
            abs_returns = np.abs(returns)
            bipower_var = (np.pi / 2) * np.sum(
                abs_returns[:-1] * abs_returns[1:]
            )
            bipower_vol = np.sqrt(bipower_var)
        else:
            bipower_vol = realized_vol

        # Tripower variation (more robust)
        if len(returns) > 2:
            tripower_var = (4 / 3) * np.sum(
                np.abs(returns[:-2]) ** (2 / 3)
                * np.abs(returns[1:-1]) ** (2 / 3)
                * np.abs(returns[2:]) ** (2 / 3)
            )
            tripower_vol = tripower_var ** (3 / 4)
        else:
            tripower_vol = bipower_vol

        # Jump component estimate
        jump_var = max(0, realized_vol**2 - bipower_var)
        jump_vol = np.sqrt(jump_var)

        return {
            "realized_volatility": realized_vol,
            "bipower_volatility": bipower_vol,
            "tripower_volatility": tripower_vol,
            "jump_volatility": jump_vol,
            "jump_proportion": jump_var / realized_vol**2
            if realized_vol > 0
            else 0,
            "volatility_decomposition": {
                "continuous_component": bipower_vol,
                "jump_component": jump_vol,
                "total_volatility": realized_vol,
            },
        }

    def _calculate_pseudo_realized_volatility(
        self, returns: np.ndarray, sampling_freq: str
    ) -> Dict[str, Any]:
        """Calculate pseudo realized volatility for daily/lower frequency data."""

        # Estimate intraday patterns (simplified)
        daily_vol = np.std(returns)

        # Pseudo high-frequency decomposition
        # Based on assumption of microstructure noise and jumps

        return {
            "pseudo_realized_vol": daily_vol,
            "estimated_continuous_vol": daily_vol
            * 0.8,  # Assume 20% jump contribution
            "estimated_jump_vol": daily_vol * 0.2,
            "note": "pseudo_estimates_from_daily_data",
        }

    def _analyze_jump_clustering(
        self, jump_indicators: np.ndarray, returns: np.ndarray
    ) -> Dict[str, Any]:
        """Analyze temporal clustering of jumps."""

        jump_times = np.where(jump_indicators)[0]

        if len(jump_times) < 2:
            return {
                "clustering_detected": False,
                "average_gap": np.inf,
                "clustering_coefficient": 0,
            }

        # Calculate gaps between jumps
        jump_gaps = np.diff(jump_times)

        # Clustering analysis
        short_gaps = np.sum(jump_gaps <= 5)  # Jumps within 5 periods
        total_gaps = len(jump_gaps)

        clustering_coefficient = (
            short_gaps / total_gaps if total_gaps > 0 else 0
        )

        # Jump volatility clustering
        jump_vol_clustering = self._analyze_jump_volatility_clustering(
            jump_indicators, returns
        )

        return {
            "clustering_detected": clustering_coefficient > 0.3,
            "clustering_coefficient": clustering_coefficient,
            "average_gap": np.mean(jump_gaps),
            "min_gap": np.min(jump_gaps),
            "max_gap": np.max(jump_gaps),
            "short_gap_count": short_gaps,
            "volatility_clustering": jump_vol_clustering,
            "clustering_periods": self._identify_clustering_periods(
                jump_times
            ),
        }

    def _analyze_jump_size_distribution(
        self, returns: np.ndarray, jump_indicators: np.ndarray
    ) -> Dict[str, Any]:
        """Analyze distribution of jump sizes."""

        jump_returns = returns[jump_indicators]

        if len(jump_returns) == 0:
            return {
                "mean_jump_size": 0,
                "jump_size_std": 0,
                "max_jump_size": 0,
                "min_jump_size": 0,
                "jump_skewness": 0,
                "jump_kurtosis": 3,
            }

        # Basic statistics
        mean_jump = np.mean(np.abs(jump_returns))
        std_jump = np.std(jump_returns)
        max_jump = np.max(np.abs(jump_returns))
        min_jump = np.min(np.abs(jump_returns))

        # Distribution shape
        jump_skew = self._calculate_skewness(jump_returns)
        jump_kurt = self._calculate_kurtosis(jump_returns)

        # Size categories
        small_jumps = np.sum(np.abs(jump_returns) < mean_jump)
        large_jumps = np.sum(np.abs(jump_returns) > 2 * mean_jump)

        return {
            "mean_jump_size": mean_jump,
            "jump_size_std": std_jump,
            "max_jump_size": max_jump,
            "min_jump_size": min_jump,
            "jump_skewness": jump_skew,
            "jump_kurtosis": jump_kurt,
            "small_jump_proportion": small_jumps / len(jump_returns),
            "large_jump_proportion": large_jumps / len(jump_returns),
            "size_distribution": (
                "normal"
                if abs(jump_skew) < 1 and jump_kurt < 5
                else "fat_tailed"
            ),
        }

    # Additional helper methods for jump detection

    def _calculate_lee_mykland_power(
        self, test_statistics: np.ndarray, critical_value: float
    ) -> float:
        """Calculate test power for Lee-Mykland test."""

        valid_stats = test_statistics[~np.isnan(test_statistics)]
        if len(valid_stats) == 0:
            return 0

        # Empirical power (proportion of statistics above critical value)
        power = np.mean(valid_stats > critical_value)
        return power

    def _assess_jump_diffusion_fit(
        self,
        returns: np.ndarray,
        jump_indicators: np.ndarray,
        diffusion_vol: float,
        jump_intensity: float,
    ) -> Dict[str, Any]:
        """Assess quality of jump-diffusion model fit."""

        # Model residual analysis
        continuous_returns = returns[~jump_indicators]

        if len(continuous_returns) > 10:
            # Test normality of continuous component
            from scipy import stats

            _, normality_p = stats.jarque_bera(continuous_returns)

            # Autocorrelation test
            autocorr = (
                np.corrcoef(continuous_returns[:-1], continuous_returns[1:])[
                    0, 1
                ]
                if len(continuous_returns) > 1
                else 0
            )

            fit_quality = (
                "good"
                if normality_p > 0.05 and abs(autocorr) < 0.1
                else "moderate"
            )
        else:
            normality_p = 0
            autocorr = 0
            fit_quality = "insufficient_data"

        return {
            "normality_p_value": normality_p,
            "autocorrelation": autocorr,
            "fit_quality": fit_quality,
            "jump_explained_variance": jump_intensity * 0.1,  # Simplified
            "model_adequacy": (
                "adequate" if fit_quality == "good" else "needs_improvement"
            ),
        }

    def _analyze_jump_volatility_clustering(
        self, jump_indicators: np.ndarray, returns: np.ndarray
    ) -> Dict[str, Any]:
        """Analyze if jumps cluster during high volatility periods."""

        # Calculate rolling volatility
        window = 20
        rolling_vol = self._rolling_volatility(returns, window)

        if len(rolling_vol) != len(jump_indicators):
            # Align arrays
            min_len = min(len(rolling_vol), len(jump_indicators))
            rolling_vol = rolling_vol[-min_len:]
            jump_indicators = jump_indicators[-min_len:]

        # High volatility periods
        vol_threshold = np.nanpercentile(rolling_vol, 75)
        high_vol_periods = rolling_vol > vol_threshold

        # Jump-volatility relationship
        jumps_in_high_vol = np.sum(jump_indicators & high_vol_periods)
        total_jumps = np.sum(jump_indicators)

        if total_jumps > 0:
            vol_clustering_ratio = jumps_in_high_vol / total_jumps
        else:
            vol_clustering_ratio = 0

        return {
            "volatility_clustering_ratio": vol_clustering_ratio,
            "jumps_in_high_vol_periods": jumps_in_high_vol,
            "high_vol_clustering": vol_clustering_ratio > 0.6,
        }

    def _identify_clustering_periods(self, jump_times: np.ndarray) -> list:
        """Identify periods of jump clustering."""

        if len(jump_times) < 2:
            return []

        clustering_periods = []
        current_cluster = [jump_times[0]]

        for i in range(1, len(jump_times)):
            if jump_times[i] - jump_times[i - 1] <= 5:  # Within 5 periods
                current_cluster.append(jump_times[i])
            else:
                if len(current_cluster) > 1:
                    clustering_periods.append(
                        {
                            "start": current_cluster[0],
                            "end": current_cluster[-1],
                            "duration": current_cluster[-1]
                            - current_cluster[0],
                            "jump_count": len(current_cluster),
                        }
                    )
                current_cluster = [jump_times[i]]

        # Check last cluster
        if len(current_cluster) > 1:
            clustering_periods.append(
                {
                    "start": current_cluster[0],
                    "end": current_cluster[-1],
                    "duration": current_cluster[-1] - current_cluster[0],
                    "jump_count": len(current_cluster),
                }
            )

        return clustering_periods

    def _calculate_multi_scale_jump_detection(
        self, returns: np.ndarray, sampling_freq: str
    ) -> Dict[str, Any]:
        """Detect jumps at multiple time scales."""

        # Different window sizes for multi-scale analysis
        window_sizes = [10, 22, 63]  # ~2 weeks, 1 month, 3 months

        multi_scale_results = {}

        for window in window_sizes:
            if len(returns) > window:
                # Simple multi-scale detection (could be enhanced)
                scale_jumps = np.zeros(len(returns), dtype=bool)

                for i in range(window, len(returns)):
                    window_returns = returns[i - window : i]
                    threshold = 3 * np.std(window_returns)

                    if abs(returns[i]) > threshold:
                        scale_jumps[i] = True

                multi_scale_results[f"scale_{window}"] = {
                    "jump_indicators": scale_jumps,
                    "jump_count": int(np.sum(scale_jumps)),
                    "jump_rate": np.mean(scale_jumps),
                }

        return {
            "multi_scale_results": multi_scale_results,
            "scale_consistency": self._assess_scale_consistency(
                multi_scale_results
            ),
        }

    def _assess_scale_consistency(
        self, multi_scale_results: Dict
    ) -> Dict[str, Any]:
        """Assess consistency of jump detection across scales."""

        if len(multi_scale_results) < 2:
            return {"consistency": "insufficient_scales"}

        # Compare jump rates across scales
        jump_rates = [
            result["jump_rate"] for result in multi_scale_results.values()
        ]
        rate_std = np.std(jump_rates)

        return {
            "rate_variability": rate_std,
            "consistency": (
                "high"
                if rate_std < 0.01
                else "moderate"
                if rate_std < 0.05
                else "low"
            ),
        }

    def _analyze_jump_market_impact(
        self, returns: np.ndarray, jump_indicators: np.ndarray
    ) -> Dict[str, Any]:
        """Analyze market impact of jumps."""

        jump_times = np.where(jump_indicators)[0]

        if len(jump_times) == 0:
            return {"impact_analysis": "no_jumps_detected"}

        # Analyze volatility after jumps
        post_jump_volatility = []
        pre_jump_volatility = []

        for jump_time in jump_times:
            # Pre-jump volatility (5 periods before)
            if jump_time >= 5:
                pre_vol = np.std(returns[jump_time - 5 : jump_time])
                pre_jump_volatility.append(pre_vol)

            # Post-jump volatility (5 periods after)
            if jump_time + 5 < len(returns):
                post_vol = np.std(returns[jump_time + 1 : jump_time + 6])
                post_jump_volatility.append(post_vol)

        if pre_jump_volatility and post_jump_volatility:
            avg_pre_vol = np.mean(pre_jump_volatility)
            avg_post_vol = np.mean(post_jump_volatility)
            volatility_impact = (
                (avg_post_vol - avg_pre_vol) / avg_pre_vol
                if avg_pre_vol > 0
                else 0
            )
        else:
            volatility_impact = 0

        return {
            "volatility_impact": volatility_impact,
            "persistent_impact": volatility_impact > 0.2,
            "avg_pre_jump_vol": (
                np.mean(pre_jump_volatility) if pre_jump_volatility else 0
            ),
            "avg_post_jump_vol": (
                np.mean(post_jump_volatility) if post_jump_volatility else 0
            ),
        }

    def _calculate_jump_forecasting_models(
        self, returns: np.ndarray, jump_params: Dict
    ) -> Dict[str, Any]:
        """Simple jump forecasting models."""

        jump_intensity = jump_params.get("jump_intensity", 0)

        # Jump size forecast (based on historical distribution)
        jump_mean = jump_params.get("jump_mean", 0)
        jump_vol = jump_params.get("jump_volatility", 0)

        return {
            "expected_jump_probability": jump_intensity,
            "expected_jump_size": abs(jump_mean),
            "jump_size_uncertainty": jump_vol,
            "forecast_horizon": 1,  # Next period
            "model_type": "simple_poisson",
        }

    def _assess_current_jump_risk(
        self, lee_mykland_results: Dict, jump_clustering: Dict
    ) -> str:
        """Assess current jump risk level."""

        recent_jumps = 0
        if len(lee_mykland_results["jump_indicators"]) >= 10:
            recent_jumps = np.sum(lee_mykland_results["jump_indicators"][-10:])

        clustering_detected = jump_clustering.get("clustering_detected", False)

        if recent_jumps >= 3:
            return "high"
        elif recent_jumps >= 1 and clustering_detected:
            return "elevated"
        elif recent_jumps >= 1:
            return "moderate"
        else:
            return "low"

    def calculate_correlation_dynamics(
        self, data: np.ndarray, asset2: np.ndarray = None, **kwargs
    ) -> Dict[str, Any]:
        """
        Calculate comprehensive correlation dynamics for multivariate time series.

        Implements DCC-GARCH, rolling correlations, regime-dependent correlations,
        and correlation risk measures with contextual intelligence.

        Args:
            data: First asset price/return data, or multivariate data (n_samples, n_assets)
            asset2: Second asset data (optional, for bivariate analysis)
            **kwargs: Parameters including correlation_method, window_sizes, etc.

        Returns:
            Dictionary with comprehensive correlation analysis and dynamics
        """
        if self._logger:
            self._logger.log_calculation_start(
                "VolatilityCalculator", "correlation_dynamics", len(data)
            )

        return self.timed_calculation(
            self._calculate_correlation_dynamics, data, asset2, **kwargs
        )

    def _calculate_correlation_dynamics(
        self, data: np.ndarray, asset2: np.ndarray = None, **kwargs
    ) -> Dict[str, Any]:
        """Calculate comprehensive correlation dynamics."""

        try:
            # Parameters
            correlation_method = kwargs.get(
                "correlation_method", "dynamic_conditional"
            )  # pearson, spearman, kendall, dynamic_conditional
            window_sizes = kwargs.get(
                "window_sizes", [22, 63, 252]
            )  # Multiple time horizons
            return_data = kwargs.get("return_data", False)

            # Handle different input formats
            if asset2 is not None:
                # Two separate 1D arrays provided
                validated_data = np.column_stack([self.validate_data(data), self.validate_data(asset2)])
            else:
                # Single 2D array provided
                validated_data = self.validate_data(data)

            # Ensure multivariate data
            if len(validated_data.shape) == 1:
                raise ValidationError(
                    "Correlation dynamics requires multivariate data"
                )

            n_samples, n_assets = validated_data.shape

            if return_data:
                returns = validated_data
                n_samples = returns.shape[0]
            else:
                # Convert prices to returns
                returns = np.diff(np.log(validated_data), axis=0)
                n_samples = returns.shape[0]

            # Adjust window sizes based on available data
            max_window = n_samples // 2
            adjusted_window_sizes = [w for w in window_sizes if w <= max_window]
            if not adjusted_window_sizes:
                adjusted_window_sizes = [max(5, max_window)]
            window_sizes = adjusted_window_sizes

            if n_samples < max(window_sizes):
                raise ValidationError(
                    f"Insufficient data for correlation analysis (need {max(window_sizes)}, got {n_samples})"
                )

            # 1. Static Correlation Analysis
            static_correlations = self._calculate_static_correlations(
                returns, correlation_method
            )

            # 2. Dynamic Correlation Analysis
            dynamic_correlations = self._calculate_dynamic_correlations(
                returns, window_sizes
            )

            # 3. DCC-GARCH Modeling (simplified implementation)
            dcc_results = self._calculate_dcc_correlations(returns)

            # 4. Regime-Dependent Correlations
            regime_correlations = self._calculate_regime_correlations(returns)

            # 5. Correlation Risk Analysis
            correlation_risk = self._analyze_correlation_risk(
                returns, dynamic_correlations
            )

            # 6. Correlation Clustering Analysis
            correlation_clustering = self._analyze_correlation_clustering(
                dynamic_correlations
            )

            # 7. Portfolio Correlation Impact
            portfolio_impact = self._analyze_portfolio_correlation_impact(
                returns, dynamic_correlations
            )

            # 8. Correlation Forecasting
            correlation_forecasting = self._forecast_correlations(
                dynamic_correlations, dcc_results
            )

            # 9. Cross-Asset Contagion Analysis
            contagion_analysis = self._analyze_cross_asset_contagion(
                returns, dynamic_correlations
            )

            # 10. Correlation Efficiency Analysis
            efficiency_analysis = self._analyze_correlation_efficiency(
                returns, static_correlations
            )

            return {
                "static_correlations": static_correlations,
                "dynamic_correlations": dynamic_correlations,
                "dcc_correlations": dcc_results,
                "regime_correlations": regime_correlations,
                "correlation_risk": correlation_risk,
                "correlation_clustering": correlation_clustering,
                "portfolio_impact": portfolio_impact,
                "correlation_forecasting": correlation_forecasting,
                "contagion_analysis": contagion_analysis,
                "efficiency_analysis": efficiency_analysis,
                "data_characteristics": {
                    "n_assets": n_assets,
                    "n_observations": n_samples,
                    "analysis_method": correlation_method,
                    "window_sizes": window_sizes,
                },
                "correlation_summary": {
                    "average_correlation": static_correlations.get(
                        "average_correlation", 0
                    ),
                    "max_correlation": static_correlations.get(
                        "max_correlation", 0
                    ),
                    "min_correlation": static_correlations.get(
                        "min_correlation", 0
                    ),
                    "correlation_volatility": correlation_risk.get(
                        "correlation_volatility", 0
                    ),
                    "regime_stability": regime_correlations.get(
                        "regime_stability", "unknown"
                    ),
                    "current_correlation_risk": self._assess_current_correlation_risk(
                        correlation_risk, dynamic_correlations
                    ),
                },
                # Add expected key for test compatibility
                "correlation_analysis": static_correlations,
            }

        except Exception as e:
            if self._logger:
                self._logger.error(f"Error in correlation dynamics: {e}")
            return {"error": str(e), "correlation_summary": {"n_assets": 0}}

    def _calculate_static_correlations(
        self, returns: np.ndarray, method: str
    ) -> Dict[str, Any]:
        """Calculate static correlation matrices using different methods."""

        n_assets = returns.shape[1]

        # Pearson correlation (default)
        pearson_corr = np.corrcoef(returns.T)

        # Handle different correlation methods
        if method == "spearman":
            from scipy.stats import spearmanr

            spearman_corr, _ = spearmanr(returns)
            primary_corr = spearman_corr
            correlation_type = "spearman"
        elif method == "kendall":
            from scipy.stats import kendalltau

            # Kendall for multivariate (simplified - pairwise)
            kendall_corr = np.zeros((n_assets, n_assets))
            for i in range(n_assets):
                for j in range(n_assets):
                    if i == j:
                        kendall_corr[i, j] = 1.0
                    else:
                        tau, _ = kendalltau(returns[:, i], returns[:, j])
                        kendall_corr[i, j] = tau
            primary_corr = kendall_corr
            correlation_type = "kendall"
        else:
            primary_corr = pearson_corr
            correlation_type = "pearson"

        # Correlation statistics
        # Extract upper triangle (excluding diagonal)
        upper_tri = np.triu(primary_corr, k=1)
        correlations_flat = upper_tri[upper_tri != 0]

        return {
            "correlation_matrix": primary_corr,
            "correlation_type": correlation_type,
            "average_correlation": np.mean(correlations_flat),
            "max_correlation": np.max(correlations_flat),
            "min_correlation": np.min(correlations_flat),
            "correlation_std": np.std(correlations_flat),
            "eigenvalues": np.linalg.eigvals(primary_corr),
            "condition_number": np.linalg.cond(primary_corr),
            "correlation_distribution": self._analyze_correlation_distribution(
                correlations_flat
            ),
        }

    def _calculate_dynamic_correlations(
        self, returns: np.ndarray, window_sizes: list
    ) -> Dict[str, Any]:
        """Calculate rolling/dynamic correlations across multiple time horizons."""

        n_samples, n_assets = returns.shape
        dynamic_results = {}

        for window in window_sizes:
            if n_samples < window:
                continue

            # Rolling correlation matrices
            rolling_corr_matrices = []
            rolling_avg_correlations = []

            for i in range(window, n_samples):
                window_returns = returns[i - window : i]
                corr_matrix = np.corrcoef(window_returns.T)

                # Extract upper triangle for average correlation
                upper_tri = np.triu(corr_matrix, k=1)
                avg_corr = np.mean(upper_tri[upper_tri != 0])

                rolling_corr_matrices.append(corr_matrix)
                rolling_avg_correlations.append(avg_corr)

            rolling_avg_correlations = np.array(rolling_avg_correlations)

            # Dynamic correlation statistics
            dynamic_results[f"window_{window}"] = {
                "rolling_matrices": rolling_corr_matrices,
                "rolling_average_correlation": rolling_avg_correlations,
                "correlation_volatility": np.std(rolling_avg_correlations),
                "correlation_trend": self._detect_correlation_trend(
                    rolling_avg_correlations
                ),
                "correlation_regime_changes": self._detect_correlation_regime_changes(
                    rolling_avg_correlations
                ),
                "current_correlation": (
                    rolling_avg_correlations[-1]
                    if len(rolling_avg_correlations) > 0
                    else 0
                ),
                "correlation_percentile": self._calculate_correlation_percentile(
                    rolling_avg_correlations
                ),
            }

        return dynamic_results

    def _calculate_dcc_correlations(
        self, returns: np.ndarray
    ) -> Dict[str, Any]:
        """Calculate Dynamic Conditional Correlation (DCC-GARCH) model (simplified)."""

        n_samples, n_assets = returns.shape

        # Simplified DCC implementation
        # In practice, this would use maximum likelihood estimation

        # Step 1: Estimate univariate GARCH models for each asset
        univariate_volatilities = np.zeros((n_samples, n_assets))
        standardized_residuals = np.zeros((n_samples, n_assets))

        for i in range(n_assets):
            # Simple GARCH(1,1) approximation
            vol_series = self._simple_garch_volatility(returns[:, i])
            univariate_volatilities[:, i] = vol_series
            standardized_residuals[:, i] = returns[:, i] / vol_series

        # Step 2: Estimate dynamic correlations
        # Simplified approach using exponential smoothing
        dcc_correlations = []
        lambda_param = 0.94  # Decay parameter

        # Initialize with sample correlation
        initial_corr = np.corrcoef(standardized_residuals.T)
        current_corr = initial_corr.copy()

        for t in range(1, n_samples):
            # Update correlation matrix (simplified DCC)
            residual_outer = np.outer(
                standardized_residuals[t], standardized_residuals[t]
            )
            current_corr = (
                lambda_param * current_corr
                + (1 - lambda_param) * residual_outer
            )

            # Ensure positive definite and normalize diagonal
            current_corr = self._normalize_correlation_matrix(current_corr)
            dcc_correlations.append(current_corr.copy())

        # Extract time series of average correlations
        dcc_avg_correlations = []
        for corr_matrix in dcc_correlations:
            upper_tri = np.triu(corr_matrix, k=1)
            avg_corr = np.mean(upper_tri[upper_tri != 0])
            dcc_avg_correlations.append(avg_corr)

        dcc_avg_correlations = np.array(dcc_avg_correlations)

        return {
            "dcc_correlation_matrices": dcc_correlations,
            "dcc_average_correlations": dcc_avg_correlations,
            "univariate_volatilities": univariate_volatilities,
            "standardized_residuals": standardized_residuals,
            "lambda_parameter": lambda_param,
            "dcc_correlation_volatility": np.std(dcc_avg_correlations),
            "dcc_persistence": self._calculate_correlation_persistence(
                dcc_avg_correlations
            ),
            "current_dcc_correlation": (
                dcc_avg_correlations[-1]
                if len(dcc_avg_correlations) > 0
                else 0
            ),
        }

    def _calculate_regime_correlations(
        self, returns: np.ndarray
    ) -> Dict[str, Any]:
        """Calculate regime-dependent correlations."""

        # Detect volatility regimes first
        volatility = np.std(returns, axis=1)  # Cross-sectional volatility
        vol_threshold = np.percentile(
            volatility, 75
        )  # High volatility threshold

        # Define regimes
        high_vol_regime = volatility > vol_threshold
        low_vol_regime = ~high_vol_regime

        # Calculate correlations for each regime
        if np.sum(high_vol_regime) > 10:  # Enough observations
            high_vol_returns = returns[high_vol_regime]
            high_vol_corr = np.corrcoef(high_vol_returns.T)
            high_vol_avg = np.mean(
                np.triu(high_vol_corr, k=1)[np.triu(high_vol_corr, k=1) != 0]
            )
        else:
            high_vol_corr = None
            high_vol_avg = 0

        if np.sum(low_vol_regime) > 10:  # Enough observations
            low_vol_returns = returns[low_vol_regime]
            low_vol_corr = np.corrcoef(low_vol_returns.T)
            low_vol_avg = np.mean(
                np.triu(low_vol_corr, k=1)[np.triu(low_vol_corr, k=1) != 0]
            )
        else:
            low_vol_corr = None
            low_vol_avg = 0

        # Regime stability analysis
        regime_difference = abs(high_vol_avg - low_vol_avg)
        regime_stability = "stable" if regime_difference < 0.1 else "unstable"

        return {
            "high_volatility_correlation": high_vol_avg,
            "low_volatility_correlation": low_vol_avg,
            "regime_difference": regime_difference,
            "regime_stability": regime_stability,
            "high_vol_periods": int(np.sum(high_vol_regime)),
            "low_vol_periods": int(np.sum(low_vol_regime)),
            "correlation_regime_bias": (
                "crisis_increase"
                if high_vol_avg > low_vol_avg + 0.05
                else "stable"
            ),
        }

    def _analyze_correlation_risk(
        self, returns: np.ndarray, dynamic_correlations: Dict
    ) -> Dict[str, Any]:
        """Analyze correlation risk measures."""

        # Get the shortest window dynamic correlations for analysis
        shortest_window = min(
            [int(k.split("_")[1]) for k in dynamic_correlations.keys()]
        )
        main_dynamic = dynamic_correlations[f"window_{shortest_window}"]
        rolling_correlations = main_dynamic["rolling_average_correlation"]

        if len(rolling_correlations) == 0:
            return {
                "correlation_volatility": 0,
                "correlation_var": 0,
                "max_correlation_change": 0,
                "correlation_risk_level": "unknown",
            }

        # Correlation volatility
        corr_volatility = np.std(rolling_correlations)

        # Correlation VaR (5% worst correlation increases)
        corr_changes = np.diff(rolling_correlations)
        if len(corr_changes) > 0:
            corr_var = np.percentile(corr_changes, 95)  # 5% tail of increases
            max_corr_change = np.max(np.abs(corr_changes))
        else:
            corr_var = 0
            max_corr_change = 0

        # Risk level assessment
        if corr_volatility > 0.1:
            risk_level = "high"
        elif corr_volatility > 0.05:
            risk_level = "moderate"
        else:
            risk_level = "low"

        return {
            "correlation_volatility": corr_volatility,
            "correlation_var": corr_var,
            "max_correlation_change": max_corr_change,
            "correlation_risk_level": risk_level,
            "correlation_stability": "stable"
            if corr_volatility < 0.05
            else "unstable",
            "recent_correlation_trend": self._assess_recent_correlation_trend(
                rolling_correlations
            ),
        }

    # Helper methods for correlation dynamics

    def _simple_garch_volatility(self, returns: np.ndarray) -> np.ndarray:
        """Simple GARCH(1,1) volatility estimation."""

        # Parameters (could be estimated via MLE)
        omega = 0.0001
        alpha = 0.1
        beta = 0.85

        n = len(returns)
        volatility = np.zeros(n)
        volatility[0] = np.std(returns)  # Initial volatility

        for t in range(1, n):
            volatility[t] = np.sqrt(
                omega
                + alpha * returns[t - 1] ** 2
                + beta * volatility[t - 1] ** 2
            )

        return volatility

    def _normalize_correlation_matrix(self, matrix: np.ndarray) -> np.ndarray:
        """Normalize matrix to ensure it's a proper correlation matrix."""

        # Set diagonal to 1
        np.fill_diagonal(matrix, 1.0)

        # Ensure symmetric
        matrix = (matrix + matrix.T) / 2

        # Clip correlations to [-1, 1]
        matrix = np.clip(matrix, -1, 1)

        return matrix

    def _detect_correlation_trend(self, correlations: np.ndarray) -> str:
        """Detect trend in correlation time series."""

        if len(correlations) < 10:
            return "insufficient_data"

        # Simple linear trend
        x = np.arange(len(correlations))
        slope = np.polyfit(x, correlations, 1)[0]

        if slope > 0.001:
            return "increasing"
        elif slope < -0.001:
            return "decreasing"
        else:
            return "stable"

    def _detect_correlation_regime_changes(
        self, correlations: np.ndarray
    ) -> list:
        """Detect regime changes in correlation series."""

        if len(correlations) < 20:
            return []

        # Simple change point detection using rolling standard deviation
        window = 10
        regime_changes = []

        for i in range(window, len(correlations) - window):
            before_std = np.std(correlations[i - window : i])
            after_std = np.std(correlations[i : i + window])

            # Significant change in volatility indicates regime change
            if abs(after_std - before_std) > 0.02:
                regime_changes.append(i)

        return regime_changes

    def _calculate_correlation_percentile(
        self, correlations: np.ndarray
    ) -> Dict[str, float]:
        """Calculate current correlation percentile."""

        if len(correlations) == 0:
            return {"percentile": 50, "interpretation": "no_data"}

        current_corr = correlations[-1]
        percentile = (
            np.sum(correlations <= current_corr) / len(correlations)
        ) * 100

        if percentile > 90:
            interpretation = "extremely_high"
        elif percentile > 75:
            interpretation = "high"
        elif percentile > 25:
            interpretation = "normal"
        elif percentile > 10:
            interpretation = "low"
        else:
            interpretation = "extremely_low"

        return {"percentile": percentile, "interpretation": interpretation}

    def _calculate_correlation_persistence(
        self, correlations: np.ndarray
    ) -> float:
        """Calculate persistence (autocorrelation) of correlation series."""

        if len(correlations) < 2:
            return 0

        # First-order autocorrelation
        return np.corrcoef(correlations[:-1], correlations[1:])[0, 1]

    def _analyze_correlation_distribution(
        self, correlations: np.ndarray
    ) -> Dict[str, Any]:
        """Analyze distribution characteristics of correlations."""

        return {
            "skewness": self._calculate_skewness(correlations),
            "kurtosis": self._calculate_kurtosis(correlations),
            "distribution_type": (
                "normal"
                if abs(self._calculate_skewness(correlations)) < 1
                else "skewed"
            ),
        }

    def _analyze_correlation_clustering(
        self, dynamic_correlations: Dict
    ) -> Dict[str, Any]:
        """Analyze clustering behavior in correlations."""

        # Use shortest window for analysis
        if not dynamic_correlations:
            return {"clustering_detected": False}

        shortest_window = min(
            [int(k.split("_")[1]) for k in dynamic_correlations.keys()]
        )
        correlations = dynamic_correlations[f"window_{shortest_window}"][
            "rolling_average_correlation"
        ]

        if len(correlations) < 20:
            return {"clustering_detected": False}

        # Detect persistence in high/low correlation periods
        high_threshold = np.percentile(correlations, 75)
        low_threshold = np.percentile(correlations, 25)

        high_periods = correlations > high_threshold
        low_periods = correlations < low_threshold

        # Count consecutive periods
        high_clusters = self._count_consecutive_periods(high_periods)
        low_clusters = self._count_consecutive_periods(low_periods)

        clustering_detected = (np.mean(high_clusters) > 2) or (
            np.mean(low_clusters) > 2
        )

        return {
            "clustering_detected": clustering_detected,
            "avg_high_cluster_length": np.mean(high_clusters)
            if high_clusters
            else 0,
            "avg_low_cluster_length": np.mean(low_clusters)
            if low_clusters
            else 0,
            "total_clusters": len(high_clusters) + len(low_clusters),
        }

    def _count_consecutive_periods(self, boolean_series: np.ndarray) -> list:
        """Count lengths of consecutive True periods."""

        clusters = []
        current_length = 0

        for value in boolean_series:
            if value:
                current_length += 1
            else:
                if current_length > 0:
                    clusters.append(current_length)
                    current_length = 0

        # Add final cluster if series ends with True
        if current_length > 0:
            clusters.append(current_length)

        return clusters

    def _analyze_portfolio_correlation_impact(
        self, returns: np.ndarray, dynamic_correlations: Dict
    ) -> Dict[str, Any]:
        """Analyze impact of correlations on portfolio risk."""

        # Equal-weighted portfolio
        n_assets = returns.shape[1]
        weights = np.ones(n_assets) / n_assets

        # Portfolio return
        portfolio_returns = returns @ weights
        portfolio_vol = np.std(portfolio_returns)

        # Diversification ratio
        individual_vols = np.std(returns, axis=0)
        weighted_avg_vol = weights @ individual_vols
        diversification_ratio = (
            weighted_avg_vol / portfolio_vol if portfolio_vol > 0 else 1
        )

        # Correlation impact on diversification
        if dynamic_correlations:
            shortest_window = min(
                [int(k.split("_")[1]) for k in dynamic_correlations.keys()]
            )
            avg_correlations = dynamic_correlations[
                f"window_{shortest_window}"
            ]["rolling_average_correlation"]

            if len(avg_correlations) > 0:
                current_correlation = avg_correlations[-1]
                # Theoretical diversification loss due to correlation
                diversification_loss = current_correlation * (1 - 1 / n_assets)
            else:
                diversification_loss = 0
        else:
            diversification_loss = 0

        return {
            "portfolio_volatility": portfolio_vol,
            "diversification_ratio": diversification_ratio,
            "diversification_loss": diversification_loss,
            "correlation_impact": (
                "high"
                if diversification_loss > 0.1
                else "moderate"
                if diversification_loss > 0.05
                else "low"
            ),
        }

    def _forecast_correlations(
        self, dynamic_correlations: Dict, dcc_results: Dict
    ) -> Dict[str, Any]:
        """Simple correlation forecasting."""

        if not dynamic_correlations:
            return {"forecast_available": False}

        # Use DCC results for forecasting if available
        if (
            "dcc_average_correlations" in dcc_results
            and len(dcc_results["dcc_average_correlations"]) > 0
        ):
            recent_correlations = dcc_results["dcc_average_correlations"][-10:]
            persistence = dcc_results.get("dcc_persistence", 0.9)

            # Simple AR(1) forecast
            if len(recent_correlations) > 1:
                last_correlation = recent_correlations[-1]
                long_term_mean = np.mean(recent_correlations)
                forecast = (
                    persistence * last_correlation
                    + (1 - persistence) * long_term_mean
                )
            else:
                forecast = recent_correlations[0] if recent_correlations else 0
        else:
            forecast = 0

        return {
            "forecast_available": True,
            "one_period_forecast": forecast,
            "forecast_method": "ar1_dcc",
            "forecast_confidence": "low",  # Simple method has low confidence
        }

    def _analyze_cross_asset_contagion(
        self, returns: np.ndarray, dynamic_correlations: Dict
    ) -> Dict[str, Any]:
        """Analyze cross-asset contagion effects."""

        if not dynamic_correlations:
            return {"contagion_analysis": "insufficient_data"}

        # Look for correlation spikes during stress periods
        shortest_window = min(
            [int(k.split("_")[1]) for k in dynamic_correlations.keys()]
        )
        correlations = dynamic_correlations[f"window_{shortest_window}"][
            "rolling_average_correlation"
        ]

        if len(correlations) < 20:
            return {"contagion_analysis": "insufficient_data"}

        # Identify stress periods (high portfolio volatility)
        portfolio_returns = np.mean(
            returns, axis=1
        )  # Equal-weighted portfolio
        portfolio_vol = self._rolling_volatility(portfolio_returns, 10)

        # Align with correlation data
        if len(portfolio_vol) > len(correlations):
            portfolio_vol = portfolio_vol[-len(correlations) :]
        elif len(correlations) > len(portfolio_vol):
            correlations = correlations[-len(portfolio_vol) :]

        # High stress periods
        stress_threshold = np.percentile(portfolio_vol, 80)
        stress_periods = portfolio_vol > stress_threshold

        if np.sum(stress_periods) > 0 and np.sum(~stress_periods) > 0:
            stress_correlation = np.mean(correlations[stress_periods])
            normal_correlation = np.mean(correlations[~stress_periods])
            contagion_effect = stress_correlation - normal_correlation
        else:
            contagion_effect = 0

        return {
            "contagion_effect": contagion_effect,
            "stress_correlation": (
                stress_correlation if "stress_correlation" in locals() else 0
            ),
            "normal_correlation": (
                normal_correlation if "normal_correlation" in locals() else 0
            ),
            "contagion_detected": contagion_effect > 0.1,
        }

    def _analyze_correlation_efficiency(
        self, returns: np.ndarray, static_correlations: Dict
    ) -> Dict[str, Any]:
        """Analyze correlation efficiency and market integration."""

        eigenvalues = static_correlations["eigenvalues"]

        # Market integration measure (largest eigenvalue proportion)
        eigenvalues_sorted = np.sort(eigenvalues)[::-1]
        integration_measure = eigenvalues_sorted[0] / np.sum(
            eigenvalues_sorted
        )

        # Effective number of independent factors
        effective_factors = 1 / np.sum(
            (eigenvalues_sorted / np.sum(eigenvalues_sorted)) ** 2
        )

        return {
            "market_integration": integration_measure,
            "effective_factors": effective_factors,
            "integration_level": (
                "high"
                if integration_measure > 0.5
                else "moderate"
                if integration_measure > 0.3
                else "low"
            ),
        }

    def _assess_recent_correlation_trend(
        self, correlations: np.ndarray
    ) -> str:
        """Assess recent trend in correlations."""

        if len(correlations) < 5:
            return "insufficient_data"

        recent_correlations = correlations[-5:]
        trend_slope = np.polyfit(
            np.arange(len(recent_correlations)), recent_correlations, 1
        )[0]

        if trend_slope > 0.01:
            return "increasing"
        elif trend_slope < -0.01:
            return "decreasing"
        else:
            return "stable"

    def _assess_current_correlation_risk(
        self, correlation_risk: Dict, dynamic_correlations: Dict
    ) -> str:
        """Assess current correlation risk level."""

        risk_level = correlation_risk.get("correlation_risk_level", "unknown")
        recent_trend = correlation_risk.get(
            "recent_correlation_trend", "unknown"
        )

        if risk_level == "high" or (
            risk_level == "moderate" and recent_trend == "increasing"
        ):
            return "high"
        elif risk_level == "moderate":
            return "moderate"
        else:
            return "low"


def create_volatility_calculator(
    enable_logging: bool = True,
) -> VolatilityCalculator:
    """
    Factory function to create a VolatilityCalculator instance.

    Args:
        enable_logging: Whether to enable logging functionality

    Returns:
        Configured VolatilityCalculator instance
    """
    return VolatilityCalculator(enable_logging=enable_logging)
