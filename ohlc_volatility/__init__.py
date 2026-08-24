"""
ohlc-volatility
===============

A volatility calculation suite for OHLC(V) market data: classical range-based
estimators (Parkinson, Garman-Klass, Rogers-Satchell, Yang-Zhang), adaptive
Bollinger/ATR/Keltner analysis, volatility regime detection, and diagnostics
for when GARCH-family models are and are not appropriate.
"""

from .base import MathCalculator, ValidationError
from .volatility import VolatilityCalculator

__all__ = ["VolatilityCalculator", "MathCalculator", "ValidationError"]
__version__ = "0.1.0"
