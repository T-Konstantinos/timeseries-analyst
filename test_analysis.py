import numpy as np
import pandas as pd
import pytest
import sys
import os
from unittest.mock import MagicMock

# Stub out tkinter and TkAgg before importing analysis (not available in CI)
sys.modules['tkinter'] = MagicMock()
sys.modules['tkinter.ttk'] = MagicMock()
sys.modules['tkinter.messagebox'] = MagicMock()
sys.modules['tkinter.filedialog'] = MagicMock()
sys.modules['tkinter.simpledialog'] = MagicMock()

import matplotlib
matplotlib.use('Agg')  # headless backend — must be set before pyplot import

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis import (
    TrendAnalyzer,
    StationarityTest,
    SeasonalityAnalyzer,
    DifferenceAnalyzer,
    AutocorrelationAnalyzer,
    HurstAnalyzer,
    MovingAverageAnalyzer,
    ATRAnalyzer,
)


# ── TrendAnalyzer ────────────────────────────────────────────────────────────

def test_trend_returns_correct_number_of_results():
    data = np.arange(100, dtype=float)
    ranges = [(0, 49), (50, 99)]
    results = TrendAnalyzer.calculate_ranges_trend(data, ranges)
    assert len(results) == 2

def test_trend_slope_positive_for_rising_data():
    data = np.linspace(100, 200, 50)
    results = TrendAnalyzer.calculate_ranges_trend(data, [(0, 49)])
    assert results[0]['slope'] > 0

def test_trend_slope_negative_for_falling_data():
    data = np.linspace(200, 100, 50)
    results = TrendAnalyzer.calculate_ranges_trend(data, [(0, 49)])
    assert results[0]['slope'] < 0

def test_trend_r_squared_near_one_for_linear_data():
    data = np.linspace(0, 100, 50)
    results = TrendAnalyzer.calculate_ranges_trend(data, [(0, 49)])
    assert results[0]['r_squared'] > 0.999

def test_trend_result_keys():
    data = np.ones(20)
    results = TrendAnalyzer.calculate_ranges_trend(data, [(0, 19)])
    keys = results[0].keys()
    for k in ['slope', 'intercept', 'r_squared', 'points']:
        assert k in keys


# ── StationarityTest ─────────────────────────────────────────────────────────

def test_stationary_returns_bool():
    data = np.random.randn(100) + 50
    result = StationarityTest.test(data)
    assert isinstance(result, bool)

def test_constant_series_is_stationary():
    data = np.full(100, 5.0)
    # std is 0 so diff% is 0 — passes mean threshold
    result = StationarityTest.test(data, mean_threshold=20, std_threshold=3)
    assert result is True

def test_strongly_trending_series_not_stationary():
    # Exponential growth: both mean AND std differ significantly between halves
    data = np.exp(np.linspace(0, 5, 100))
    result = StationarityTest.test(data, mean_threshold=1, std_threshold=1)
    assert result is False

def test_stationarity_with_nan_values():
    data = np.full(100, 50.0)
    data[10] = np.nan
    data[60] = np.nan
    result = StationarityTest.test(data)
    assert isinstance(result, bool)


# ── DifferenceAnalyzer ───────────────────────────────────────────────────────

def test_differences_length_matches_input():
    prices = np.array([100, 110, 105, 120], dtype=float)
    diff, pct = DifferenceAnalyzer.calculate_differences(prices)
    assert len(diff) == len(prices)
    assert len(pct) == len(prices)

def test_differences_first_value_is_zero():
    prices = np.array([100, 110, 105], dtype=float)
    diff, pct = DifferenceAnalyzer.calculate_differences(prices)
    assert diff[0] == 0.0
    assert pct[0] == 0.0

def test_differences_correct_values():
    prices = np.array([100.0, 110.0, 99.0])
    diff, pct = DifferenceAnalyzer.calculate_differences(prices)
    assert abs(diff[1] - 10.0) < 1e-6
    assert abs(diff[2] - (-11.0)) < 1e-6
    assert abs(pct[1] - 10.0) < 1e-6

def test_differences_raises_on_single_value():
    with pytest.raises(ValueError):
        DifferenceAnalyzer.calculate_differences(np.array([100.0]))

def test_trust_zones_returns_two_arrays():
    prices = np.linspace(100, 200, 50)
    diff, pct = DifferenceAnalyzer.calculate_differences(prices)
    tr, ptr = DifferenceAnalyzer.calculate_trust_zones(diff, pct)
    assert len(tr) == 2
    assert len(ptr) == 2

def test_trust_zones_min_less_than_max():
    prices = np.random.randn(50) * 10 + 100
    diff, pct = DifferenceAnalyzer.calculate_differences(prices)
    tr, ptr = DifferenceAnalyzer.calculate_trust_zones(diff, pct)
    assert tr[0] < tr[1]
    assert ptr[0] < ptr[1]


# ── AutocorrelationAnalyzer ──────────────────────────────────────────────────

def test_autocorrelation_lag0_is_one():
    data = np.random.randn(50)
    results = AutocorrelationAnalyzer.calculate(data, max_lag=3, print_table=False)
    assert abs(results[0][4] - 1.0) < 1e-6

def test_autocorrelation_returns_correct_number_of_lags():
    data = np.random.randn(50)
    results = AutocorrelationAnalyzer.calculate(data, max_lag=5, print_table=False)
    assert len(results) == 6  # lags 0..5

def test_autocorrelation_raises_on_too_few_points():
    with pytest.raises(ValueError):
        AutocorrelationAnalyzer.calculate(np.array([1.0]), max_lag=1, print_table=False)

def test_autocorrelation_raises_when_lag_exceeds_length():
    data = np.random.randn(10)
    with pytest.raises(ValueError):
        AutocorrelationAnalyzer.calculate(data, max_lag=10, print_table=False)

def test_autocorrelation_constant_raises():
    data = np.ones(20)
    with pytest.raises(ValueError):
        AutocorrelationAnalyzer.calculate(data, max_lag=3, print_table=False)


# ── MovingAverageAnalyzer ────────────────────────────────────────────────────

def test_ma_length_matches_input():
    data = np.arange(50, dtype=float)
    ma = MovingAverageAnalyzer.calculate(data, window=5)
    assert len(ma) == len(data)

def test_ma_first_values_are_nan():
    data = np.arange(20, dtype=float)
    ma = MovingAverageAnalyzer.calculate(data, window=5)
    assert np.all(np.isnan(ma[:4]))

def test_ma_values_correct():
    data = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=float)
    ma = MovingAverageAnalyzer.calculate(data, window=3)
    assert abs(ma[2] - 2.0) < 1e-6
    assert abs(ma[4] - 4.0) < 1e-6


# ── HurstAnalyzer ────────────────────────────────────────────────────────────

def test_hurst_returns_float():
    prices = np.cumsum(np.random.randn(64)) + 100
    result = HurstAnalyzer.analyze(prices, max_n=32, max_groups=8)
    assert isinstance(result, float)

def test_hurst_in_valid_range():
    prices = np.cumsum(np.random.randn(64)) + 100
    result = HurstAnalyzer.analyze(prices, max_n=32, max_groups=8)
    # Hurst exponent is typically between 0 and 1 for most series
    assert -0.5 < result < 1.5

def test_hurst_returns_none_for_too_few_groups():
    prices = np.random.randn(32) + 100
    result = HurstAnalyzer.analyze(prices, max_n=32, max_groups=64)
    assert result is None


# ── ATRAnalyzer ──────────────────────────────────────────────────────────────

def make_ohlc(n=60):
    """Create a simple OHLC dataframe for testing."""
    np.random.seed(42)
    price = np.cumsum(np.random.randn(n)) + 100
    return pd.DataFrame({
        'open':  price - 1,
        'high':  price + 2,
        'low':   price - 2,
        'price': price,
    })

def test_atr_returns_dict():
    df = make_ohlc()
    result = ATRAnalyzer.calculate(df, size=50)
    assert isinstance(result, dict)

def test_atr_result_keys():
    df = make_ohlc()
    result = ATRAnalyzer.calculate(df, size=50)
    for key in ['average_true_range', 'average_price', 'atr_over_ap', 'classification']:
        assert key in result

def test_atr_is_positive():
    df = make_ohlc()
    result = ATRAnalyzer.calculate(df, size=50)
    assert result['average_true_range'] > 0

def test_atr_classification_is_string():
    df = make_ohlc()
    result = ATRAnalyzer.calculate(df, size=50)
    assert isinstance(result['classification'], str)

def test_atr_raises_on_missing_columns():
    df = pd.DataFrame({'open': [1, 2], 'price': [1, 2]})
    with pytest.raises(ValueError):
        ATRAnalyzer.calculate(df, size=2)


# ── SeasonalityAnalyzer ──────────────────────────────────────────────────────

def test_seasonality_output_shape():
    pm = np.sin(np.linspace(0, 4 * np.pi, 300))
    peaks = [4]
    p_list, s = SeasonalityAnalyzer.calculate_seasonality(pm, peaks, size=300)
    assert s.shape == (300, 1)
    assert len(p_list) == 1
    assert len(p_list[0]) == 4

def test_seasonality_raises_on_insufficient_data():
    pm = np.ones(10)
    with pytest.raises(ValueError):
        SeasonalityAnalyzer.calculate_seasonality(pm, [5], size=10)
