"""
Time Series Analysis Toolkit
==================================
A general-purpose toolkit for analyzing any financial or numeric time series data.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('TkAgg')  # Use TkAgg backend for thread-safe plotting
import matplotlib.pyplot as plt
from matplotlib.dates import DateFormatter
from scipy.interpolate import CubicSpline
import datetime


# ============================================================================
# DATA LOADING & PREPROCESSING
# ============================================================================

class DataLoader:
    """Handle data loading and preprocessing operations."""
    
    @staticmethod
    def read_timeseries_excel(path: str,
                             date_col: str = "Date",
                             global_time_col: str = "Global Time",
                             price_col: str = "Price",
                             sheet_name=0) -> pd.DataFrame:
        """
        Read and clean time series data from Excel.
        
        Parameters
        ----------
        path : str
            Path to Excel file
        date_col : str
            Name of date column
        global_time_col : str
            Name of global time column
        price_col : str
            Name of price column
        sheet_name : int or str
            Sheet to read
            
        Returns
        -------
        pd.DataFrame
            Cleaned dataframe with date, global_time, and price
        """
        # Read Excel
        df = pd.read_excel(path, sheet_name=sheet_name)
        
        # Validate columns
        needed = [date_col, global_time_col, price_col]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            raise ValueError(
                f"Missing columns: {missing}\n"
                f"Available columns: {list(df.columns)}"
            )
        
        df = df[needed].copy()
        
        # Clean date column
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce") 
        df[date_col] = df[date_col].dt.strftime('%d-%m-%Y')
        
        # Clean global time
        df[global_time_col] = pd.to_numeric(df[global_time_col], errors="coerce")
        
        # Clean price (remove thousands separators)
        df[price_col] = (
            df[price_col]
            .astype(str)
            .str.replace(" ", "", regex=False)
            .str.replace(",", "", regex=False)
        )
        df[price_col] = pd.to_numeric(df[price_col], errors="coerce")
        
        # Drop invalid rows
        df = df.dropna(subset=needed).reset_index(drop=True)
        
        return df
    
    @staticmethod
    def print_data_summary(dates, global_times, prices, max_rows=20):
        """Print formatted summary of loaded data."""
        print("\n" + "="*50)
        print("DATA SUMMARY")
        print("="*50)
        
        format_str = "{:<12} {:<12} {:<12}"
        print(format_str.format("Date", "Global Time", "Price"))
        print("-"*50)
        
        n = min(len(dates), max_rows)
        for i in range(n):
            print(format_str.format(
                dates[i],
                f"{global_times[i]:.0f}",
                f"{prices[i]:.2f}"
            ))
        
        if len(dates) > max_rows:
            print(f"... ({len(dates) - max_rows} more rows)")
        
        print("="*50)
        print(f"Total rows: {len(dates)}\n")


# ============================================================================
# TREND ANALYSIS
# ============================================================================

class TrendAnalyzer:
    """Analyze trends in time series data."""
    
    @staticmethod
    def calculate_ranges_trend(data, ranges):
        """
        Calculate linear trend for specified ranges.
        
        Parameters
        ----------
        data : array-like
            Price data
        ranges : list of tuples
            List of (start_idx, end_idx) pairs
            
        Returns
        -------
        list of dict
            Trend statistics for each range
        """
        results = []
        
        for start_idx, end_idx in ranges:
            y = data[start_idx:(end_idx + 1)]
            x = np.arange(1, len(y) + 1)
            
            # Linear regression
            slope, intercept = np.polyfit(x, y, 1)
            
            # R-squared
            y_pred = slope * x + intercept
            ss_res = np.sum((y - y_pred) ** 2)
            ss_tot = np.sum((y - np.mean(y)) ** 2)
            r_squared = 1 - (ss_res / ss_tot)
            
            results.append({
                'start_idx': start_idx,
                'end_idx': end_idx,
                'points': end_idx - start_idx + 1,
                'slope': slope,
                'intercept': intercept,
                'r_squared': r_squared
            })
        
        return results
    
    @staticmethod
    def print_trend_results(results):
        """Display trend analysis results."""
        print("\n" + "="*70)
        print("TREND ANALYSIS RESULTS")
        print("="*70)
        
        format_str = "{:<12} {:<10} {:<15} {:<15} {:<10}"
        print(format_str.format("Range", "Points", "Slope", "Intercept", "R²"))
        print("-"*70)
        
        for data in results:
            print(format_str.format(
                f"{data['start_idx']}-{data['end_idx']}",
                f"{data['points']}",
                f"{data['slope']:.4f}",
                f"{data['intercept']:.4f}",
                f"{data['r_squared']:.4f}"
            ))
        
        print("="*70 + "\n")
    
    @staticmethod
    def calculate_trendline_values(slopes_intercepts, ranges):
        """Calculate trendline values for all ranges."""
        max_idx = max(end_idx for _, end_idx in ranges)
        trendline = np.zeros(max_idx + 1)
        
        for i, (start_idx, end_idx) in enumerate(ranges):
            slope, intercept = slopes_intercepts[i]
            local_time = np.arange(1, end_idx - start_idx + 2)
            trendline[start_idx:end_idx + 1] = intercept + slope * local_time
        
        return trendline


# ============================================================================
# STATIONARITY TESTING
# ============================================================================

class StationarityTest:
    """Test for stationarity in time series."""
    
    @staticmethod
    def test(timeseries, mean_threshold=20, std_threshold=3) -> bool:
        """
        Test if time series is stationary.
        
        Parameters
        ----------
        timeseries : array-like
            Time series data
        mean_threshold : float
            Maximum allowed mean difference percentage
        std_threshold : float
            Maximum allowed std deviation difference percentage
            
        Returns
        -------
        bool
            True if stationary, False otherwise
        """
        # Handle NaN values
        if np.any(np.isnan(timeseries)):
            valid_indices = np.where(~np.isnan(timeseries))[0]
            half = len(valid_indices) // 2
            first_half = timeseries[valid_indices[:half]]
            second_half = timeseries[valid_indices[half:]]
        else:
            mid_point = len(timeseries) // 2
            first_half = timeseries[:mid_point]
            second_half = timeseries[mid_point:]
        
        # Calculate statistics
        mean1, mean2 = np.mean(first_half), np.mean(second_half)
        std1, std2 = np.std(first_half, ddof=1), np.std(second_half, ddof=1)
        
        mean_diff = mean2 - mean1
        std_diff = std2 - std1
        
        mean_diff_pct = (mean_diff / mean1) * 100 if mean1 != 0 else 0
        std_diff_pct = (std_diff / std1) * 100 if std1 != 0 else 0
        
        # Print results
        print("\n" + "="*80)
        print("STATIONARITY TEST RESULTS")
        print("="*80)
        
        format_str = "{:<15} {:<15} {:<15} {:<15} {:<15}"
        print(format_str.format("Metric", "First Half", "Second Half", "Difference", "Difference %"))
        print("-"*80)
        
        print(format_str.format("Mean", f"{mean1:.2f}", f"{mean2:.2f}",
                               f"{mean_diff:.2f}", f"{mean_diff_pct:.2f}%"))
        print(format_str.format("Std Dev", f"{std1:.2f}", f"{std2:.2f}",
                               f"{std_diff:.2f}", f"{std_diff_pct:.2f}%"))
        
        print("="*80)
        
        # Determine stationarity
        is_stationary = False
        if abs(mean_diff_pct) < mean_threshold:
            print(f"✓ STATIONARY - Mean difference ({abs(mean_diff_pct):.2f}%) < {mean_threshold}%")
            is_stationary = True
        elif abs(std_diff_pct) < std_threshold:
            print(f"✓ STATIONARY - Std Dev difference ({abs(std_diff_pct):.2f}%) < {std_threshold}%")
            is_stationary = True
        else:
            print("✗ NOT STATIONARY - Both conditions failed:")
            print(f"  Mean difference: {abs(mean_diff_pct):.2f}% (threshold: {mean_threshold}%)")
            print(f"  Std Dev difference: {abs(std_diff_pct):.2f}% (threshold: {std_threshold}%)")
        
        print("="*80 + "\n")
        
        return is_stationary


# ============================================================================
# SEASONALITY ANALYSIS (FFT)
# ============================================================================

class SeasonalityAnalyzer:
    """Analyze seasonality using FFT."""
    
    @staticmethod
    def calculate_fft_components(prices, length=256):
        """Calculate FFT components for last 'length' values."""
        x = np.asarray(prices[-length:], dtype=float)
        
        fft_result = np.fft.fft(x)
        amplitude = np.abs(fft_result)
        frequency = np.fft.fftfreq(len(x))
        
        peak_list = SeasonalityAnalyzer._find_amplitude_peaks(amplitude, 4, 0.20)
        
        return amplitude, frequency, peak_list
    
    @staticmethod
    def _find_amplitude_peaks(data, lookahead=4, rel_close=0.10):
        """Find peaks in amplitude data."""
        peaks = []
        
        # Find first peak
        for i in range(1, len(data) - 1):
            if data[i - 1] < data[i] > data[i + 1]:
                peaks.append(i)
                first_peak = i
                break
        else:
            print("No peak found")
            return peaks
        
        # Search for more peaks
        for i in range(first_peak, first_peak + lookahead):
            if i <= 0 or i >= len(data) or i == first_peak:
                continue
            
            if abs(data[i] - data[first_peak]) <= rel_close * abs(data[first_peak]):
                if data[i - 1] < data[i] > data[i + 1]:
                    peaks.append(i)
        
        return peaks
    
    @staticmethod
    def calculate_seasonality(pm, peak_list, size):
        """Calculate seasonal components for each peak."""
        pm = np.asarray(pm, dtype=float)
        peak_list = [int(P) for P in peak_list]
        
        p_list = []
        
        for P in peak_list:
            if len(pm) < P * P:
                raise ValueError(f"Not enough data for P={P}")
            
            p_i = np.zeros(P)
            for j in range(P):
                vals = pm[j: j + P * P: P]
                p_i[j] = vals.sum() / P
            
            p_list.append(p_i)
        
        # Reconstruct seasonal signals
        s = np.zeros((size, len(peak_list)))
        for i, P in enumerate(peak_list):
            for t in range(size):
                s[t, i] = p_list[i][t % P]
        
        return p_list, s
    
    @staticmethod
    def print_seasonality_table(s, peak_list, max_rows=20):
        """Print seasonality values in table format."""
        print("\n" + "="*70)
        print("SEASONALITY TABLE")
        print("="*70)
        
        header = ["t"] + [f"P={P}" for P in peak_list]
        print("{:<5}".format(header[0]), end="")
        for h in header[1:]:
            print("{:>15}".format(h), end="")
        print("\n" + "-"*70)
        
        rows = min(max_rows, s.shape[0])
        for t in range(rows):
            print("{:<5}".format(t), end="")
            for i in range(len(peak_list)):
                print("{:>15.4f}".format(s[t, i]), end="")
            print()
        
        if s.shape[0] > max_rows:
            print(f"... ({s.shape[0] - max_rows} more rows)")
        
        print("="*70 + "\n")


# ============================================================================
# DIFFERENCE ANALYSIS
# ============================================================================

class DifferenceAnalyzer:
    """Analyze price differences and percentage changes."""
    
    @staticmethod
    def calculate_differences(price):
        """Calculate absolute and percentage differences."""
        price = np.asarray(price, dtype=float)
        n = len(price)
        
        if n < 2:
            raise ValueError("Price must contain at least 2 values")
        
        # Absolute differences (first value is 0)
        diff = np.zeros(n)
        diff[1:] = np.diff(price)
        
        # Percentage differences
        pct_diff = np.zeros(n)
        pct_diff[1:] = np.diff(price) * 100 / price[:-1]
        
        return diff, pct_diff
    
    @staticmethod
    def calculate_trust_zones(differences, percentage_differences):
        """Calculate trust zones and Value at Risk."""
        trust_range = np.zeros(2)
        pct_trust_range = np.zeros(2)
        
        trust_range[0] = np.mean(differences) - 2 * np.std(differences)
        trust_range[1] = np.mean(differences) + 2 * np.std(differences)
        
        pct_trust_range[0] = np.mean(percentage_differences) - 2 * np.std(percentage_differences)
        pct_trust_range[1] = np.mean(percentage_differences) + 2 * np.std(percentage_differences)
        
        print("\n" + "="*50)
        print("TRUST ZONE & VALUE AT RISK")
        print("="*50)
        print(f"{'Metric':<25} {'Min':>12} {'Max':>12}")
        print("-"*50)
        print(f"{'Absolute':<25} {trust_range[0]:>12.4f} {trust_range[1]:>12.4f}")
        print(f"{'Percentage':<25} {pct_trust_range[0]:>11.2f}% {pct_trust_range[1]:>11.2f}%")
        print("="*50 + "\n")
        
        return trust_range, pct_trust_range


# ============================================================================
# AUTOCORRELATION ANALYSIS
# ============================================================================

class AutocorrelationAnalyzer:
    """Calculate and display autocorrelation."""
    
    @staticmethod
    def calculate(data, max_lag=10, print_table=True):
        """
        Calculate autocorrelation for given lags.
        
        Formula: r_k = sum((x[t]-mean)*(x[t-k]-mean)) / sum((x[t]-mean)^2)
        """
        x = np.asarray(data, dtype=float)
        n = x.size
        
        if n < 2:
            raise ValueError("Data must have at least 2 points")
        if max_lag >= n:
            raise ValueError("max_lag must be < len(data)")
        
        mean = x.mean()
        denom = np.sum((x - mean) ** 2)
        
        if denom == 0:
            raise ValueError("Zero variance - autocorrelation undefined")
        
        results = []
        for k in range(max_lag + 1):
            if k == 0:
                num = denom
            else:
                num = np.sum((x[k:] - mean) * (x[:-k] - mean))
            
            r = num / denom
            results.append((k, mean, num, denom, r))
        
        if print_table:
            print("\n" + "="*70)
            print("AUTOCORRELATION ANALYSIS")
            print("="*70)
            print(f"{'Lag':>3} | {'Mean':>12} | {'Numerator':>14} | {'Denominator':>14} | {'r_k':>10}")
            print("-"*70)
            for k, m, num, den, r in results:
                print(f"{k:>3} | {m:>12.6f} | {num:>14.6f} | {den:>14.6f} | {r:>10.9f}")
            print("="*70 + "\n")
        
        return results


# ============================================================================
# HURST EXPONENT
# ============================================================================

class HurstAnalyzer:
    """Calculate Hurst exponent for time series."""
    
    @staticmethod
    def analyze(price, max_n, max_groups):
        """Calculate Hurst exponent."""
        min_n = max_n // max_groups
        
        if min_n < 4:
            print("Too few groups for Hurst analysis")
            return None
        
        ns = []
        n = max_n
        while n >= min_n:
            ns.append(n)
            n //= 2
        
        per_n_results = []
        for n in ns:
            per_n_results.append(HurstAnalyzer._hurst_per_n(price, n, max_n))
        
        per_n_results = np.array(per_n_results, dtype=float)
        
        # Calculate Hurst exponent
        avg_log_rs = per_n_results[:, 1]
        log_n = per_n_results[:, 2]
        slope = np.polyfit(log_n, avg_log_rs, 1)[0]
        
        # Print results
        print("\n" + "="*60)
        print("HURST EXPONENT ANALYSIS")
        print("="*60)
        print(f"{'n':>6} {'log(avg R/S)':>20} {'log(n)':>15}")
        print("-"*60)
        
        for n, log_avg_rs, log_n_val in per_n_results:
            print(f"{n:>6.0f} {log_avg_rs:>20.6f} {log_n_val:>15.6f}")
        
        print("-"*60)
        print(f"Hurst Exponent: {slope:.6f}")
        print("="*60 + "\n")
        
        return slope
    
    @staticmethod
    def _hurst_per_n(price, n, length):
        """Calculate R/S statistics for window size n."""
        length_prices = np.array(price[-length:], dtype=float)
        blocks = length_prices.reshape(-1, n)
        
        avg_price = blocks.mean(axis=1)
        avg_expanded = np.repeat(avg_price, n)
        
        deviation = length_prices - avg_expanded
        dev_blocks = deviation.reshape(-1, n)
        avg_dev_blocks = np.cumsum(dev_blocks, axis=1)
        
        range_val = avg_dev_blocks.max(axis=1) - avg_dev_blocks.min(axis=1)
        std_dev = blocks.std(axis=1)
        
        rs = range_val / std_dev
        log_rs = np.log10(rs)
        log_n = np.log10(n)
        
        avg_rs = rs.mean()
        log_avg_rs = np.log10(avg_rs)
        
        return [n, log_avg_rs, log_n]


# ============================================================================
# MOVING AVERAGES
# ============================================================================

class MovingAverageAnalyzer:
    """Calculate and analyze moving averages."""
    
    @staticmethod
    def calculate(series: np.ndarray, window: int) -> np.ndarray:
        """Calculate simple moving average."""
        ma = np.full(len(series), np.nan)
        
        for i in range(window - 1, len(series)):
            ma[i] = np.mean(series[i - window + 1:i + 1])
        
        return ma


# ============================================================================
# ATR (AVERAGE TRUE RANGE)
# ============================================================================

class ATRAnalyzer:
    """Calculate Average True Range for volatility analysis."""
    
    @staticmethod
    def calculate(data, size: int = 14, price_col: str = None,
                 high_col: str = "high", low_col: str = "low",
                 open_col: str = "open", close_col: str = "close"):
        """
        Calculate empirical ATR on last 'size' rows.
        
        True Range:
          - First row: TR = High - Low
          - Other rows: TR = max(High - Low, |High - Close_prev|, |Close_prev - Low|)
        
        Classification (ATR/AP ratio):
          < 0.03: Stable
          0.03-0.05: Weakly unstable
          0.05-0.10: Unstable
          >= 0.10: Fully unstable
        """
        df = pd.DataFrame(data).copy()
        
        if price_col is None:
            price_col = close_col if close_col in df.columns else "price"
        
        if close_col not in df.columns:
            close_col = price_col
        
        required = {high_col, low_col, open_col, price_col, close_col}
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"Missing columns: {missing}")
        
        # Take last 'size' rows
        w = df.iloc[-size:].reset_index(drop=True)
        
        H = w[high_col].astype(float).to_numpy()
        L = w[low_col].astype(float).to_numpy()
        C = w[close_col].astype(float).to_numpy()
        P = w[price_col].astype(float).to_numpy()
        
        n = len(w)
        if n == 0:
            raise ValueError("No data after slicing")
        
        # Calculate True Range
        TR = np.full(n, np.nan, dtype=float)
        TR[0] = H[0] - L[0]
        
        if n >= 2:
            prevC = C[:-1]
            hl = H[1:] - L[1:]
            hc = np.abs(H[1:] - prevC)
            cl = np.abs(prevC - L[1:])
            TR[1:] = np.maximum.reduce([hl, hc, cl])
        
        atr = float(np.nanmean(TR))
        ap = float(np.nanmean(P))
        ratio = atr / ap if ap != 0 else np.nan
        
        # Classification
        if np.isnan(ratio):
            label = "Unknown (NaN or zero average price)"
        elif ratio < 0.03:
            label = "Stable"
        elif ratio < 0.05:
            label = "Weakly Unstable"
        elif ratio < 0.10:
            label = "Unstable"
        else:
            label = "Fully Unstable"
        
        print("\n" + "="*50)
        print("ATR VOLATILITY ANALYSIS")
        print("="*50)
        print(f"{'Average True Range':<25} {atr:>15.4f}")
        print(f"{'Average Price':<25} {ap:>15.4f}")
        print(f"{'ATR / AP Ratio':<25} {ratio*100:>14.2f}%")
        print("-"*50)
        print(f"{'Classification':<25} {label:>15}")
        print("="*50 + "\n")
        
        return {
            "window": w,
            "true_ranges": TR,
            "average_true_range": atr,
            "average_price": ap,
            "atr_over_ap": ratio,
            "classification": label,
        }


# ============================================================================
# VISUALIZATION
# ============================================================================

class Visualizer:
    """Handle all plotting operations."""
    
    @staticmethod
    def plot_timeseries_with_trendlines(prices, dates, global_times, trendline_values, ranges):
        """
        Plot price timeseries with trendlines for different ranges.
        
        Parameters
        ----------
        prices : array-like
            Price data
        dates : array-like
            Date strings in 'DD-MM-YYYY' format
        global_times : array-like
            Global time indices
        trendline_values : array-like
            Calculated trendline values
        ranges : list of tuples
            List of (start_idx, end_idx) pairs defining ranges
        """
        datetime_dates = [datetime.datetime.strptime(date, '%d-%m-%Y') for date in dates]
        
        plt.figure(figsize=(15, 8), dpi=100)
        
        plt.plot(datetime_dates, prices, label='Actual Prices',
                color='blue', alpha=0.6, linewidth=2.5)
        
        colors = ['red', 'green', 'orange', 'purple']
        for i, ((start_idx, end_idx), color) in enumerate(zip(ranges, colors)):
            plt.plot(
                datetime_dates[start_idx:end_idx + 1],
                trendline_values[start_idx:end_idx + 1],
                label=f'Trendline {i + 1}',
                color=color,
                linestyle='--',
                linewidth=2.5
            )
        
        plt.title('Time Series with Trendlines', fontsize=16, fontweight='bold')
        plt.xlabel('Date', fontsize=14, fontweight='bold')
        plt.ylabel('Price', fontsize=14, fontweight='bold')
        plt.grid(True, linestyle='--', alpha=0.7, linewidth=1)
        plt.legend(loc='best', fontsize=12, frameon=True,
                  facecolor='white', edgecolor='gray', framealpha=0.9)
        plt.gcf().autofmt_xdate()
        ax = plt.gca()
        ax.xaxis.set_major_formatter(DateFormatter('%d-%m-%Y'))
        plt.xticks(fontsize=12)
        plt.yticks(fontsize=12)
        plt.tight_layout()
        plt.show(block=False)  # Non-blocking show
        plt.pause(0.1)  # Small pause to ensure window appears
    
    @staticmethod
    def plot_fft_spectrum(amp, k, peak_list):
        """
        Plot single-sided FFT magnitude spectrum with detected peaks.
        
        Parameters
        ----------
        amp : array-like
            FFT amplitude/magnitude data
        k : array-like
            Frequency bin indices
        peak_list : list
            List of peak indices to highlight
        """
        fig, ax = plt.subplots(figsize=(12, 6))
        
        pos_indices = np.where(k >= 1)[0]
        ax.plot(k[pos_indices], amp[pos_indices], 'b-', linewidth=1.5, label='|FFT|')
        
        print("\n" + "="*50)
        print("DETECTED FFT PEAKS")
        print("="*50)
        print(f"{'Bin (k)':<10} {'Amplitude':>15}")
        print("-"*50)
        
        for peak_idx in peak_list:
            if peak_idx >= 1:
                peak_amp = amp[peak_idx]
                print(f"{peak_idx:<10} {peak_amp:>15.4f}")
                ax.plot(peak_idx, peak_amp, 'ro', markersize=8)
                ax.annotate(f'k={peak_idx}', (peak_idx, peak_amp),
                           xytext=(5, 5), textcoords='offset points')
                ax.axvline(x=peak_idx, color='r', linestyle='--', alpha=0.3)
        
        print("="*50 + "\n")
        
        # Inset zoom
        axins = ax.inset_axes([0.55, 0.55, 0.4, 0.35])
        zoom_indices = np.where((k >= 1) & (k <= 20))[0]
        axins.plot(k[zoom_indices], amp[zoom_indices], 'b-', linewidth=1.5)
        
        for peak_idx in peak_list:
            if 1 <= peak_idx <= 20:
                peak_amp = amp[peak_idx]
                axins.plot(peak_idx, peak_amp, 'ro', markersize=8)
                axins.annotate(f'k={peak_idx}', (peak_idx, peak_amp),
                              xytext=(5, 5), textcoords='offset points')
                axins.axvline(x=peak_idx, color='r', linestyle='--', alpha=0.3)
        
        axins.set_xlim(1, 20)
        axins.set_ylim(0, 1.1 * np.max(amp[zoom_indices]))
        axins.grid(True, linestyle='--', alpha=0.7)
        
        ax.set_xlabel('Frequency Bin (k)', fontsize=12)
        ax.set_ylabel('FFT Magnitude', fontsize=12)
        ax.set_title('Single-Sided FFT Magnitude Spectrum', fontsize=14)
        ax.grid(True, linestyle='--', alpha=0.7)
        ax.indicate_inset_zoom(axins, edgecolor="black")
        
        plt.tight_layout()
        plt.show(block=False)
        plt.pause(0.1)
    
    @staticmethod
    def plot_seasonality(s, peak_list, max_points=40):
        """
        Plot seasonality signals for different periods.
        
        Parameters
        ----------
        s : array-like (2D)
            Seasonality values (time x periods)
        peak_list : list
            List of period values
        max_points : int
            Maximum number of points to plot
        """
        plot_points = min(max_points, s.shape[0])
        t = np.arange(plot_points)
        
        plt.figure(figsize=(10, 5))
        for i, P in enumerate(peak_list):
            plt.plot(t, s[:plot_points, i], marker="o", label=f"S(t), P={P}")
        
        plt.title(f"Seasonality Signals (first {plot_points} points)")
        plt.xlabel("t")
        plt.ylabel("Seasonality Value")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.show(block=False)
        plt.pause(0.1)
    
    @staticmethod
    def plot_residuals(residuals, peaks, max_points=300):
        """
        Plot residuals for each detected peak/period.
        
        Parameters
        ----------
        residuals : array-like (2D)
            Residual values (time x peaks)
        peaks : list
            List of peak identifiers
        max_points : int
            Maximum number of points to plot
        """
        residuals = np.asarray(residuals)
        K = len(peaks)
        n = min(max_points, residuals.shape[0])
        
        fig, axes = plt.subplots(K, 1, figsize=(10, 3 * K), sharex=True)
        if K == 1:
            axes = [axes]
        
        for i in range(K):
            axes[i].plot(residuals[:n, i], linewidth=2)
            axes[i].axhline(0, color="black", linestyle="--", alpha=0.5)
            axes[i].set_title(f"Residuals – Peak {peaks[i]}")
            axes[i].grid(True, alpha=0.3)
        
        axes[-1].set_xlabel("t")
        plt.tight_layout()
        plt.show(block=False)
        plt.pause(0.1)
    
    @staticmethod
    def plot_differences(price, diff, pct_diff, title="Price Differences"):
        """
        Plot absolute and percentage price differences on dual y-axes.
        
        Parameters
        ----------
        price : array-like
            Price data
        diff : array-like
            Absolute differences
        pct_diff : array-like
            Percentage differences
        title : str
            Plot title
        """
        t = np.arange(len(price))
        
        fig, ax1 = plt.subplots(figsize=(18, 6))
        
        ax1.plot(t, diff, linewidth=2, color='blue')
        ax1.set_xlabel("t", fontsize=12)
        ax1.set_ylabel("Δ Price", fontsize=12, color='blue')
        ax1.tick_params(axis='y', labelcolor='blue')
        ax1.grid(True, alpha=0.3)
        
        ax2 = ax1.twinx()
        ax2.plot(t, pct_diff, linewidth=2, color='red', alpha=0.5)
        ax2.set_ylabel("Pct Δ Price (%)", fontsize=12, color='red')
        ax2.tick_params(axis='y', labelcolor='red')
        
        plt.title(title, fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.show(block=False)
        plt.pause(0.1)
    
    @staticmethod
    def plot_phase_smooth(residuals):
        """
        Plot phase space diagram showing residuals[t] vs residuals[t+1].
        
        Parameters
        ----------
        residuals : array-like
            Residual values (can be 1D or 2D)
        """
        R = np.asarray(residuals, dtype=float)
        
        if R.ndim == 1:
            R = R.reshape(-1, 1)
        
        T, k = R.shape
        if T < 2:
            raise ValueError("Need at least 2 points")
        
        fig, axes = plt.subplots(1, k, figsize=(6 * k, 6))
        if k == 1:
            axes = [axes]
        
        for col, ax in enumerate(axes):
            r = R[:, col]
            x = r[:-1]
            y = r[1:]
            
            xs, ys = Visualizer._smooth_xy_arclen(x, y, n=1500)
            
            m = max(np.nanmax(np.abs(xs)), np.nanmax(np.abs(ys)))
            pad = 0.08 * m if m > 0 else 1.0
            ax.set_xlim(-m - pad, m + pad)
            ax.set_ylim(-m - pad, m + pad)
            
            ax.plot(xs, ys, linewidth=0.9, alpha=0.9)
            ax.scatter(x, y, s=8, alpha=0.25)
            
            ax.axhline(0, linewidth=0.6, color='black')
            ax.axvline(0, linewidth=0.6, color='black')
            ax.grid(alpha=0.3)
            ax.set_xlabel("residuals(t)")
            ax.set_ylabel("residuals(t+1)")
            ax.set_title(f"Phase Diagram E{col+1}")
        
        plt.tight_layout()
        plt.show(block=False)
        plt.pause(0.1)
    
    @staticmethod
    def plot_scatter_smooth(a, b, name_a="a", name_b="b"):
        """
        Plot smooth scatter plots comparing two arrays.
        
        Parameters
        ----------
        a, b : array-like
            Arrays to compare (can be 1D or 2D)
        name_a, name_b : str
            Names for axis labels
        """
        A = np.asarray(a, float)
        B = np.asarray(b, float)
        
        if A.ndim == 1:
            A = A.reshape(-1, 1)
        if B.ndim == 1:
            B = B.reshape(-1, 1)
        
        if A.shape[0] != B.shape[0]:
            raise ValueError("Arrays must have the same length")
        
        ka, kb = A.shape[1], B.shape[1]
        
        if ka == kb:
            pairs = [(i, i) for i in range(ka)]
        elif ka == 1:
            pairs = [(0, j) for j in range(kb)]
        elif kb == 1:
            pairs = [(i, 0) for i in range(ka)]
        else:
            raise ValueError("Incompatible array shapes")
        
        fig, axes = plt.subplots(1, len(pairs), figsize=(6 * len(pairs), 6))
        if len(pairs) == 1:
            axes = [axes]
        
        for idx, ax in enumerate(axes):
            ia, ib = pairs[idx]
            x = A[:, ia]
            y = B[:, ib]
            
            xs, ys = Visualizer._smooth_xy_arclen(x, y)
            
            m = max(np.nanmax(np.abs(xs)), np.nanmax(np.abs(ys)))
            pad = 0.08 * m if m > 0 else 1.0
            ax.set_xlim(-m - pad, m + pad)
            ax.set_ylim(-m - pad, m + pad)
            
            ax.plot(xs, ys, linewidth=0.9)
            ax.scatter(x, y, s=8, alpha=0.25)
            
            ax.axhline(0, linewidth=0.6, color='black')
            ax.axvline(0, linewidth=0.6, color='black')
            ax.grid(alpha=0.3)
            
            xa = f"{name_a}{ia+1}" if ka > 1 else name_a
            yb = f"{name_b}{ib+1}" if kb > 1 else name_b
            
            ax.set_xlabel(xa)
            ax.set_ylabel(yb)
            ax.set_title(f"{xa} – {yb}")
        
        plt.tight_layout()
        plt.show(block=False)
        plt.pause(0.1)
    
    @staticmethod
    def plot_moving_averages(prices: np.ndarray):
        """
        Plot prices with 20-period and 50-period moving averages.
        
        Parameters
        ----------
        prices : array-like
            Price data
            
        Returns
        -------
        tuple
            (ma20, ma50) - Calculated moving averages
        """
        ma20 = MovingAverageAnalyzer.calculate(prices, 20)
        ma50 = MovingAverageAnalyzer.calculate(prices, 50)
        
        t = np.arange(len(prices))
        
        plt.figure(figsize=(12, 6))
        
        plt.plot(t, prices, label="Price", linewidth=1, color='blue')
        plt.plot(t, ma20, label="MA(20)", linewidth=2, color='orange')
        plt.plot(t, ma50, label="MA(50)", linewidth=2, color='red')
        
        plt.title("Price & Moving Averages", fontsize=14, fontweight='bold')
        plt.xlabel("Time")
        plt.ylabel("Price")
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.show(block=False)
        plt.pause(0.1)
        
        return ma20, ma50
    
    @staticmethod
    def plot_amplitude_spectrum(amplitude, frequency, peak_list):
        """
        Plot two-sided FFT amplitude spectrum with detected peaks.
        
        Parameters
        ----------
        amplitude : array-like
            FFT amplitude data
        frequency : array-like
            Frequency data
        peak_list : list
            List of peak indices to highlight
        """
        plt.figure(figsize=(12, 6))
        
        # Plot full spectrum
        plt.plot(frequency, amplitude, 'b-', linewidth=1.5, label='Magnitude Spectrum')
        
        # Highlight peaks
        for peak_idx in peak_list:
            plt.plot(frequency[peak_idx], amplitude[peak_idx], 'ro',
                     markersize=10, label=f'Peak at k={peak_idx}')
        
        plt.title('Two-sided FFT Magnitude Spectrum', fontsize=14, fontweight='bold')
        plt.xlabel('Frequency')
        plt.ylabel('Magnitude')
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.show(block=False)
        plt.pause(0.1)
    
    @staticmethod
    def plot_seasonality_columns(s, max_points=40):
        """
        Plot each seasonality column in separate subplots.
        
        Parameters
        ----------
        s : array-like (2D)
            Seasonality values (time x periods)
        max_points : int
            Maximum number of points to plot
        """
        n_rows, n_cols = s.shape
        n = min(max_points, n_rows)
        
        fig, axes = plt.subplots(
            n_cols, 1,
            figsize=(10, 3 * n_cols),
            sharex=True
        )
        
        # Handle single column case
        if n_cols == 1:
            axes = [axes]
        
        for i in range(n_cols):
            axes[i].plot(s[:n, i], linewidth=2, color=f'C{i}')
            axes[i].set_title(f"Seasonality S{i+1}", fontweight='bold')
            axes[i].set_ylabel("Value")
            axes[i].grid(True, alpha=0.3)
        
        axes[-1].set_xlabel("Time (t)")
        plt.suptitle(f"Seasonality Components (first {n} points)", 
                     fontsize=14, fontweight='bold', y=0.995)
        plt.tight_layout()
        plt.show(block=False)
        plt.pause(0.1)
    
    @staticmethod
    def plot_difference_distribution(pct_diff, step):
        """
        Plot percentage frequency distribution of first differences.
        
        Parameters
        ----------
        pct_diff : array-like
            Percentage differences
        step : float
            Bin size for histogram
        """
        price = pct_diff
        
        p_min = price.min()
        p_max = price.max()
        
        # Create bins
        bins = np.arange(p_min, p_max + step, step)
        
        # Histogram
        counts, _ = np.histogram(price, bins=bins)
        
        # Average prices per range
        avg_prices = []
        for i in range(len(bins) - 1):
            mask = (price >= bins[i]) & (price < bins[i + 1])
            avg_prices.append(price[mask].mean() if mask.any() else np.nan)
        
        # Percentage frequency
        percent_freq = counts / len(price) * 100
        
        # Create DataFrame for display
        df = pd.DataFrame({
            "Range": [f"({bins[i]:.2f}, {bins[i+1]:.2f})" for i in range(len(bins) - 1)],
            "Count": counts,
            "Avg in Range": avg_prices,
            "Percent Freq": percent_freq
        })
        
        print("\n" + "="*70)
        print("DISTRIBUTION OF FIRST DIFFERENCES")
        print("="*70)
        print(df.to_string(index=False))
        print("="*70 + "\n")
        
        # Plot
        plt.figure(figsize=(12, 5))
        plt.bar(df["Range"], df["Percent Freq"], color='steelblue', alpha=0.7, edgecolor='black')
        plt.xlabel("Percentage Difference Range", fontsize=12, fontweight='bold')
        plt.ylabel("Percent Frequency (%)", fontsize=12, fontweight='bold')
        plt.title("Percentage Frequency Distribution of First Differences", 
                 fontsize=14, fontweight='bold')
        plt.xticks(rotation=45, ha='right')
        plt.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.show(block=False)
        plt.pause(0.1)
    
    @staticmethod
    def _smooth_xy_arclen(x, y, n=1500):
        """
        Smooth x-y data using cubic spline interpolation based on arc length.
        
        Parameters
        ----------
        x, y : array-like
            Input coordinates
        n : int
            Number of interpolation points
            
        Returns
        -------
        tuple
            (x_smooth, y_smooth) - Smoothed coordinates
        """
        x = np.asarray(x, dtype=float).ravel()
        y = np.asarray(y, dtype=float).ravel()
        mask = np.isfinite(x) & np.isfinite(y)
        x = x[mask]
        y = y[mask]
        
        if len(x) < 4:
            return x, y
        
        dx = np.diff(x)
        dy = np.diff(y)
        t = np.concatenate([[0.0], np.cumsum(np.hypot(dx, dy))])
        if t[-1] == 0:
            return x, y
        t = t / t[-1]
        
        csx = CubicSpline(t, x)
        csy = CubicSpline(t, y)
        
        tf = np.linspace(0, 1, n)
        return csx(tf), csy(tf)


# ============================================================================
# UI APPLICATION
# ============================================================================

import tkinter as tk
from tkinter import ttk, messagebox, filedialog, simpledialog
import threading


class ParameterDialog:
    """Dialog for configuring analysis parameters."""
    
    def __init__(self, parent, title, parameters):
        """
        Create parameter configuration dialog.
        
        Parameters
        ----------
        parent : tk.Widget
            Parent widget
        title : str
            Dialog title
        parameters : list of dict
            List of parameter specifications with keys:
            - 'name': parameter name
            - 'label': display label
            - 'type': 'int', 'float', 'text', or 'bool'
            - 'default': default value
            - 'help': help text explaining the parameter
            - 'min': minimum value (optional, for int/float)
            - 'max': maximum value (optional, for int/float)
        """
        self.result = None
        self.dialog = tk.Toplevel(parent)
        self.dialog.title(title)
        self.dialog.transient(parent)
        self.dialog.grab_set()
        
        # Center the dialog
        self.dialog.geometry("600x500")
        
        # Main frame with scrollbar
        main_frame = ttk.Frame(self.dialog, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Canvas and scrollbar for scrolling
        canvas = tk.Canvas(main_frame)
        scrollbar = ttk.Scrollbar(main_frame, orient="vertical", command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas)
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        # Title
        title_label = ttk.Label(
            scrollable_frame,
            text=title,
            font=('Arial', 12, 'bold')
        )
        title_label.grid(row=0, column=0, columnspan=2, pady=(0, 15), sticky=tk.W)
        
        # Create input fields
        self.inputs = {}
        row = 1
        
        for param in parameters:
            # Label
            label = ttk.Label(
                scrollable_frame,
                text=param['label'] + ":",
                font=('Arial', 9, 'bold')
            )
            label.grid(row=row, column=0, sticky=tk.W, pady=(10, 2), padx=5)
            
            # Help text
            help_label = ttk.Label(
                scrollable_frame,
                text=param['help'],
                font=('Arial', 8),
                foreground='gray',
                wraplength=500
            )
            help_label.grid(row=row+1, column=0, columnspan=2, sticky=tk.W, padx=20, pady=(0, 5))
            
            # Input widget
            if param['type'] == 'bool':
                var = tk.BooleanVar(value=param['default'])
                widget = ttk.Checkbutton(scrollable_frame, variable=var)
            else:
                var = tk.StringVar(value=str(param['default']))
                widget = ttk.Entry(scrollable_frame, textvariable=var, width=40)
            
            widget.grid(row=row+2, column=0, columnspan=2, sticky=(tk.W, tk.E), padx=5, pady=(0, 5))
            
            self.inputs[param['name']] = {
                'var': var,
                'type': param['type'],
                'min': param.get('min'),
                'max': param.get('max')
            }
            
            row += 3
        
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        # Buttons frame
        button_frame = ttk.Frame(self.dialog, padding="10")
        button_frame.pack(fill=tk.X, side=tk.BOTTOM)
        
        ttk.Button(
            button_frame,
            text="OK",
            command=self.ok_clicked,
            width=15
        ).pack(side=tk.RIGHT, padx=5)
        
        ttk.Button(
            button_frame,
            text="Cancel",
            command=self.cancel_clicked,
            width=15
        ).pack(side=tk.RIGHT)
        
        # Make dialog modal
        self.dialog.protocol("WM_DELETE_WINDOW", self.cancel_clicked)
        parent.wait_window(self.dialog)
    
    def validate_and_get_values(self):
        """Validate inputs and return values dictionary."""
        values = {}
        
        for name, input_info in self.inputs.items():
            var = input_info['var']
            param_type = input_info['type']
            
            try:
                if param_type == 'bool':
                    values[name] = var.get()
                elif param_type == 'int':
                    value = int(var.get())
                    if input_info['min'] is not None and value < input_info['min']:
                        raise ValueError(f"{name} must be >= {input_info['min']}")
                    if input_info['max'] is not None and value > input_info['max']:
                        raise ValueError(f"{name} must be <= {input_info['max']}")
                    values[name] = value
                elif param_type == 'float':
                    value = float(var.get())
                    if input_info['min'] is not None and value < input_info['min']:
                        raise ValueError(f"{name} must be >= {input_info['min']}")
                    if input_info['max'] is not None and value > input_info['max']:
                        raise ValueError(f"{name} must be <= {input_info['max']}")
                    values[name] = value
                else:  # text
                    values[name] = var.get()
            except ValueError as e:
                messagebox.showerror("Invalid Input", str(e))
                return None
        
        return values
    
    def ok_clicked(self):
        """Handle OK button click."""
        values = self.validate_and_get_values()
        if values is not None:
            self.result = values
            self.dialog.destroy()
    
    def cancel_clicked(self):
        """Handle Cancel button click."""
        self.result = None
        self.dialog.destroy()


class TimeSeriesUI:
    """Graphical User Interface for Time Series Analysis."""
    
    def __init__(self):
        """Initialize the UI application."""
        self.root = tk.Tk()
        self.root.title("Time Series Analysis Tool")
        self.root.geometry("900x700")
        self.root.resizable(True, True)
        
        # Configuration variables
        self.excel_path = tk.StringVar(value="")
        self.csv_path = tk.StringVar(value="")
        
        # Data variables
        self.data_loaded = False
        self.dates = None
        self.global_times = None
        self.prices = None
        self.trend_values = None
        self.residuals = None
        self.diff = None
        self.pct_diff = None
        self.ma20 = None
        self.ma50 = None
        
        # Default ranges
        self.ranges = [
            (0, 47),
            (48, 101),
            (102, 234),
            (235, 298)
        ]
        
        self.setup_ui()
    
    def setup_ui(self):
        """Set up the user interface components."""
        # Configure style
        style = ttk.Style()
        style.theme_use('clam')
        
        # Main container with padding
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(0, weight=1)
        main_frame.rowconfigure(2, weight=1)
        
        # ====================================================================
        # HEADER
        # ====================================================================
        header_frame = ttk.Frame(main_frame)
        header_frame.grid(row=0, column=0, sticky=(tk.W, tk.E), pady=(0, 15))
        
        title_label = ttk.Label(
            header_frame,
            text="📊 Time Series Analysis Tool",
            font=('Arial', 18, 'bold')
        )
        title_label.grid(row=0, column=0, sticky=tk.W)
        
        subtitle_label = ttk.Label(
            header_frame,
            text="Comprehensive analysis toolkit for any time series data",
            font=('Arial', 10)
        )
        subtitle_label.grid(row=1, column=0, sticky=tk.W, pady=(5, 0))
        
        # ====================================================================
        # FILE CONFIGURATION
        # ====================================================================
        config_frame = ttk.LabelFrame(main_frame, text="📁 Data Configuration", padding="10")
        config_frame.grid(row=1, column=0, sticky=(tk.W, tk.E), pady=(0, 15))
        config_frame.columnconfigure(1, weight=1)
        
        # Excel file
        ttk.Label(config_frame, text="Excel File:").grid(row=0, column=0, sticky=tk.W, pady=5)
        ttk.Entry(config_frame, textvariable=self.excel_path, width=50).grid(row=0, column=1, sticky=(tk.W, tk.E), padx=5)
        ttk.Button(config_frame, text="Browse...", command=self.browse_excel).grid(row=0, column=2, padx=5)
        
        # CSV file
        ttk.Label(config_frame, text="CSV File:").grid(row=1, column=0, sticky=tk.W, pady=5)
        ttk.Entry(config_frame, textvariable=self.csv_path, width=50).grid(row=1, column=1, sticky=(tk.W, tk.E), padx=5)
        ttk.Button(config_frame, text="Browse...", command=self.browse_csv).grid(row=1, column=2, padx=5)
        
        # Load data button
        load_btn = ttk.Button(
            config_frame,
            text="🔄 Load Data",
            command=self.load_data,
            width=20
        )
        load_btn.grid(row=2, column=0, columnspan=3, pady=(10, 0))
        
        # ====================================================================
        # ANALYSIS BUTTONS
        # ====================================================================
        analysis_frame = ttk.LabelFrame(main_frame, text="🔬 Analysis Functions", padding="10")
        analysis_frame.grid(row=2, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Create notebook for organized tabs
        notebook = ttk.Notebook(analysis_frame)
        notebook.pack(fill=tk.BOTH, expand=True)
        
        # Tab 1: Basic Analysis
        basic_tab = ttk.Frame(notebook, padding="10")
        notebook.add(basic_tab, text="Basic Analysis")
        self.create_basic_analysis_buttons(basic_tab)
        
        # Tab 2: Advanced Analysis
        advanced_tab = ttk.Frame(notebook, padding="10")
        notebook.add(advanced_tab, text="Advanced Analysis")
        self.create_advanced_analysis_buttons(advanced_tab)
        
        # Tab 3: Visualizations
        viz_tab = ttk.Frame(notebook, padding="10")
        notebook.add(viz_tab, text="Visualizations")
        self.create_visualization_buttons(viz_tab)
        
        # ====================================================================
        # STATUS BAR
        # ====================================================================
        status_frame = ttk.Frame(main_frame)
        status_frame.grid(row=3, column=0, sticky=(tk.W, tk.E), pady=(15, 0))
        
        self.status_label = ttk.Label(
            status_frame,
            text="⚪ Ready - Please load data to begin",
            font=('Arial', 9)
        )
        self.status_label.pack(side=tk.LEFT)
    
    def create_basic_analysis_buttons(self, parent):
        """Create buttons for basic analysis functions."""
        buttons_info = [
            ("📊 View Data Summary", self.show_data_summary, "Display loaded data summary"),
            ("📈 Trend Analysis", self.run_trend_analysis, "Analyze price trends across ranges"),
            ("📉 Difference Analysis", self.run_difference_analysis, "Analyze price differences"),
            ("🎯 Trust Zones & VaR", self.run_trust_zones, "Calculate trust zones and Value at Risk"),
        ]
        
        for i, (text, command, tooltip) in enumerate(buttons_info):
            btn = ttk.Button(
                parent,
                text=text,
                command=command,
                width=40
            )
            btn.grid(row=i, column=0, pady=5, padx=5, sticky=(tk.W, tk.E))
            self.create_tooltip(btn, tooltip)
    
    def create_advanced_analysis_buttons(self, parent):
        """Create buttons for advanced analysis functions."""
        buttons_info = [
            ("🔍 Stationarity Test", self.run_stationarity_test, "Test if data is stationary with custom thresholds"),
            ("🌊 FFT & Seasonality", self.run_fft_analysis, "Perform FFT and seasonality analysis"),
            ("📊 Hurst Exponent", self.run_hurst_analysis, "Calculate Hurst exponent"),
            ("🔗 Autocorrelation", self.run_autocorrelation, "Analyze autocorrelation"),
            ("📊 Moving Averages", self.run_moving_averages, "Calculate MA(20) and MA(50)"),
            ("💹 ATR Analysis", self.run_atr_analysis, "Calculate Average True Range"),
        ]
        
        for i, (text, command, tooltip) in enumerate(buttons_info):
            btn = ttk.Button(
                parent,
                text=text,
                command=command,
                width=40
            )
            btn.grid(row=i, column=0, pady=5, padx=5, sticky=(tk.W, tk.E))
            self.create_tooltip(btn, tooltip)
    
    def create_visualization_buttons(self, parent):
        """Create buttons for visualization functions."""
        buttons_info = [
            ("📈 Plot Timeseries with Trendlines", self.plot_timeseries, "Visualize prices with trend lines"),
            ("🌊 Plot FFT Spectrum (Single-Sided)", self.plot_fft, "Display single-sided FFT magnitude spectrum"),
            ("🔄 Plot Seasonality Signals", self.plot_seasonality, "Show seasonal components"),
            ("📉 Plot Residuals", self.plot_residuals, "Display residuals for each peak"),
            ("📊 Plot Differences", self.plot_differences, "Show absolute and percentage differences"),
            ("📊 Distribution of First Differences", self.plot_difference_distribution, "Percentage frequency distribution"),
            ("🔄 Phase Space Diagrams", self.plot_phase_space, "Display phase space diagrams"),
            ("📈 Moving Averages Plot", self.plot_ma, "Visualize MA(20) and MA(50) with prices"),
            ("📉 First Differences of MA(20)", self.plot_ma20_differences, "Show first differences of 20-period moving average"),
        ]
        
        for i, (text, command, tooltip) in enumerate(buttons_info):
            btn = ttk.Button(
                parent,
                text=text,
                command=command,
                width=40
            )
            btn.grid(row=i, column=0, pady=5, padx=5, sticky=(tk.W, tk.E))
            self.create_tooltip(btn, tooltip)
    
    def create_tooltip(self, widget, text):
        """Create a tooltip for a widget."""
        def on_enter(event):
            tooltip = tk.Toplevel()
            tooltip.wm_overrideredirect(True)
            tooltip.wm_geometry(f"+{event.x_root+10}+{event.y_root+10}")
            label = ttk.Label(
                tooltip,
                text=text,
                background="#ffffe0",
                relief=tk.SOLID,
                borderwidth=1,
                padding=5
            )
            label.pack()
            widget.tooltip = tooltip
        
        def on_leave(event):
            if hasattr(widget, 'tooltip'):
                widget.tooltip.destroy()
                del widget.tooltip
        
        widget.bind('<Enter>', on_enter)
        widget.bind('<Leave>', on_leave)
    
    def browse_excel(self):
        """Browse for Excel file."""
        filename = filedialog.askopenfilename(
            title="Select Excel File",
            filetypes=[("Excel files", "*.xlsx *.xls"), ("All files", "*.*")]
        )
        if filename:
            self.excel_path.set(filename)
    
    def browse_csv(self):
        """Browse for CSV file."""
        filename = filedialog.askopenfilename(
            title="Select CSV File",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        if filename:
            self.csv_path.set(filename)
    
    def update_status(self, message, status="info"):
        """Update status bar message."""
        icons = {"info": "ℹ️", "success": "✅", "error": "❌", "warning": "⚠️", "processing": "⏳"}
        icon = icons.get(status, "⚪")
        self.status_label.config(text=f"{icon} {message}")
        self.root.update()
    
    def check_data_loaded(self):
        """Check if data is loaded before running analysis."""
        if not self.data_loaded:
            messagebox.showwarning(
                "Data Not Loaded",
                "Please load data first by clicking '🔄 Load Data' button."
            )
            return False
        return True
    
    def run_in_thread(self, func):
        """Run function in a separate thread to prevent UI freezing."""
        def wrapper():
            try:
                self.update_status("Processing...", "processing")
                func()
                self.update_status("Completed successfully!", "success")
            except Exception as e:
                messagebox.showerror("Error", f"An error occurred:\n{str(e)}")
                self.update_status(f"Error: {str(e)}", "error")
        
        thread = threading.Thread(target=wrapper, daemon=True)
        thread.start()
    
    def run_plot_in_main_thread(self, func):
        """Run plotting function in main thread to avoid matplotlib issues."""
        try:
            self.update_status("Creating plot...", "processing")
            # Schedule the plot function to run in the main thread
            self.root.after(0, lambda: self._execute_plot(func))
        except Exception as e:
            messagebox.showerror("Error", f"An error occurred:\n{str(e)}")
            self.update_status(f"Error: {str(e)}", "error")
    
    def _execute_plot(self, func):
        """Execute plot function and handle completion."""
        try:
            func()
            self.update_status("Plot created successfully!", "success")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to create plot:\n{str(e)}")
            self.update_status(f"Plot error: {str(e)}", "error")
    
    # ========================================================================
    # DATA LOADING
    # ========================================================================
    
    def load_data(self):
        """Load data from Excel file."""
        def _load():
            try:
                self.update_status("Loading data...", "processing")
                
                df = DataLoader.read_timeseries_excel(self.excel_path.get())
                
                self.dates = df["Date"].to_numpy()
                self.global_times = df["Global Time"].to_numpy()
                self.prices = df["Price"].to_numpy()
                
                self.data_loaded = True
                
                messagebox.showinfo(
                    "Success",
                    f"Data loaded successfully!\n\nTotal records: {len(self.prices)}"
                )
                self.update_status(f"Data loaded - {len(self.prices)} records", "success")
                
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load data:\n{str(e)}")
                self.update_status("Failed to load data", "error")
        
        self.run_in_thread(_load)
    
    # ========================================================================
    # BASIC ANALYSIS FUNCTIONS
    # ========================================================================
    
    def show_data_summary(self):
        """Display data summary."""
        if not self.check_data_loaded():
            return
        
        def _show():
            DataLoader.print_data_summary(self.dates, self.global_times, self.prices, max_rows=20)
        
        self.run_in_thread(_show)
    
    def run_trend_analysis(self):
        """Run trend analysis."""
        if not self.check_data_loaded():
            return
        
        def _analyze():
            trend_results = TrendAnalyzer.calculate_ranges_trend(self.prices, self.ranges)
            TrendAnalyzer.print_trend_results(trend_results)
            
            slopes_intercepts = np.array([(r['slope'], r['intercept']) for r in trend_results])
            self.trend_values = TrendAnalyzer.calculate_trendline_values(slopes_intercepts, self.ranges)
        
        self.run_in_thread(_analyze)
    
    def run_stationarity_test(self):
        """Run stationarity test."""
        if not self.check_data_loaded():
            return
        
        # Parameter dialog
        params_spec = [
            {
                'name': 'data_choice',
                'label': 'Data to Test',
                'type': 'text',
                'default': 'prices',
                'help': 'Which data to test for stationarity:\n'
                       '  • "prices" - Test original price data\n'
                       '  • "differences" - Test first differences\n'
                       '  • "ma20" - Test MA(20) differences (requires MA calculation first)'
            },
            {
                'name': 'window_size',
                'label': 'Window Size (0 = all data)',
                'type': 'int',
                'default': 0,
                'min': 0,
                'max': len(self.prices) if self.prices is not None else 1000,
                'help': 'Number of most recent data points to test. Set to 0 to use all data.\n'
                       'Example: 50 will test only the last 50 prices.\n'
                       'Smaller windows focus on recent behavior and are useful for:\n'
                       '  • Detecting recent regime changes\n'
                       '  • Short-term stability analysis\n'
                       '  • Current market conditions\n'
                       'Common values: 30, 50, 100, or 0 (all data).'
            },
            {
                'name': 'mean_threshold',
                'label': 'Mean Difference Threshold (%)',
                'type': 'float',
                'default': 20.0,
                'min': 1.0,
                'max': 100.0,
                'help': 'Maximum allowed percentage difference between first and second half means. '
                       'If the absolute difference is below this threshold, the series is considered stationary based on mean. '
                       'Lower values = stricter test. Common: 15-25%.'
            },
            {
                'name': 'std_threshold',
                'label': 'Std Deviation Threshold (%)',
                'type': 'float',
                'default': 3.0,
                'min': 1.0,
                'max': 50.0,
                'help': 'Maximum allowed percentage difference between first and second half standard deviations. '
                       'If the absolute difference is below this threshold, the series is considered stationary based on variance. '
                       'Lower values = stricter test. Common: 3-10%.'
            },
            {
                'name': 'print_details',
                'label': 'Print Detailed Statistics',
                'type': 'bool',
                'default': True,
                'help': 'If checked, prints detailed statistics table showing means, std deviations, and differences for both halves.'
            }
        ]
        
        dialog = ParameterDialog(self.root, "Stationarity Test Parameters", params_spec)
        
        if dialog.result is None:
            return
        
        params = dialog.result
        
        def _test():
            # Select data to test
            data_choice = params['data_choice'].lower().strip()
            
            if data_choice == 'prices':
                data = self.prices
                data_name = "Prices"
            elif data_choice == 'differences':
                if self.diff is None:
                    self.diff, self.pct_diff = DifferenceAnalyzer.calculate_differences(self.prices)
                data = self.diff
                data_name = "First Differences"
            elif data_choice == 'ma20':
                if self.ma20 is None:
                    messagebox.showwarning(
                        "Data Not Available",
                        "MA(20) has not been calculated yet. Please run 'Moving Averages' first."
                    )
                    return
                diff_ma20, _ = DifferenceAnalyzer.calculate_differences(self.ma20)
                data = diff_ma20
                data_name = "MA(20) Differences"
            else:
                messagebox.showerror(
                    "Invalid Choice",
                    f"Unknown data choice: {data_choice}\n\n"
                    "Valid options: prices, differences, ma20"
                )
                return
            
            # Apply window size
            window_size = params['window_size']
            if window_size > 0:
                if window_size > len(data):
                    messagebox.showwarning(
                        "Invalid Window Size",
                        f"Window size ({window_size}) is larger than available data ({len(data)}).\n"
                        "Using all available data instead."
                    )
                    window_size = 0
                else:
                    data = data[-window_size:]
                    data_name = f"{data_name} (last {window_size} points)"
            else:
                data_name = f"{data_name} (all {len(data)} points)"
            
            print(f"\n{'='*80}")
            print(f"STATIONARITY TEST - {data_name}")
            print(f"{'='*80}")
            
            # Check minimum data requirement
            if len(data) < 10:
                print(f"❌ ERROR: Insufficient data ({len(data)} points). Need at least 10 points.")
                messagebox.showerror(
                    "Insufficient Data",
                    f"Only {len(data)} data points available.\n"
                    "Stationarity test requires at least 10 points."
                )
                return
            
            # Run test with custom parameters
            is_stationary = StationarityTest.test(
                data,
                mean_threshold=params['mean_threshold'],
                std_threshold=params['std_threshold']
            )
            
            result = "STATIONARY ✓" if is_stationary else "NOT STATIONARY ✗"
            
            window_info = f"Window: Last {window_size} points" if window_size > 0 else f"Window: All data ({len(data)} points)"
            
            messagebox.showinfo(
                "Stationarity Test Result",
                f"Data: {data_name}\n"
                f"{window_info}\n\n"
                f"Result: {result}\n\n"
                f"Thresholds Used:\n"
                f"  • Mean: {params['mean_threshold']}%\n"
                f"  • Std Dev: {params['std_threshold']}%\n\n"
                "See console for detailed statistics."
            )
        
        self.run_in_thread(_test)
    
    def run_difference_analysis(self):
        """Run difference analysis."""
        if not self.check_data_loaded():
            return
        
        def _analyze():
            self.diff, self.pct_diff = DifferenceAnalyzer.calculate_differences(self.prices)
            print("\n✅ Difference analysis completed!")
            print(f"   Absolute differences calculated: {len(self.diff)} values")
            print(f"   Percentage differences calculated: {len(self.pct_diff)} values")
        
        self.run_in_thread(_analyze)
    
    def run_trust_zones(self):
        """Calculate trust zones."""
        if not self.check_data_loaded():
            return
        
        if self.diff is None:
            messagebox.showinfo("Info", "Running difference analysis first...")
            self.diff, self.pct_diff = DifferenceAnalyzer.calculate_differences(self.prices)
        
        def _calculate():
            DifferenceAnalyzer.calculate_trust_zones(self.diff, self.pct_diff)
        
        self.run_in_thread(_calculate)
    
    # ========================================================================
    # ADVANCED ANALYSIS FUNCTIONS
    # ========================================================================
    
    def run_fft_analysis(self):
        """Run FFT and seasonality analysis."""
        if not self.check_data_loaded():
            return
        
        # Parameter dialog
        params_spec = [
            {
                'name': 'length',
                'label': 'FFT Length',
                'type': 'int',
                'default': 256,
                'min': 32,
                'max': len(self.prices) if self.prices is not None else 1000,
                'help': 'Number of last values to use for FFT analysis. Should be a power of 2 for optimal performance (e.g., 64, 128, 256, 512).'
            },
            {
                'name': 'lookahead',
                'label': 'Peak Lookahead',
                'type': 'int',
                'default': 4,
                'min': 1,
                'max': 20,
                'help': 'Number of bins to search around the first peak for additional peaks. Larger values find more peaks but may include noise.'
            },
            {
                'name': 'rel_close',
                'label': 'Peak Relative Closeness',
                'type': 'float',
                'default': 0.20,
                'min': 0.01,
                'max': 1.0,
                'help': 'Relative amplitude threshold (0-1) for considering peaks similar. Lower values = stricter peak detection. E.g., 0.20 means peaks within 20% of the first peak\'s amplitude.'
            },
            {
                'name': 'seasonality_size',
                'label': 'Seasonality Size',
                'type': 'int',
                'default': 300,
                'min': 100,
                'max': len(self.prices) if self.prices is not None else 1000,
                'help': 'Number of data points to use for seasonality reconstruction. Should be <= total data length.'
            }
        ]
        
        dialog = ParameterDialog(self.root, "FFT & Seasonality Parameters", params_spec)
        
        if dialog.result is None:
            return
        
        params = dialog.result
        
        def _analyze():
            # Ensure trend values are calculated
            if self.trend_values is None:
                trend_results = TrendAnalyzer.calculate_ranges_trend(self.prices, self.ranges)
                slopes_intercepts = np.array([(r['slope'], r['intercept']) for r in trend_results])
                self.trend_values = TrendAnalyzer.calculate_trendline_values(slopes_intercepts, self.ranges)
            
            # Use custom parameters
            x = np.asarray(self.prices[-params['length']:], dtype=float)
            fft_result = np.fft.fft(x)
            amp = np.abs(fft_result)
            freq = np.fft.fftfreq(len(x))
            peaks = SeasonalityAnalyzer._find_amplitude_peaks(
                amp, 
                lookahead=params['lookahead'], 
                rel_close=params['rel_close']
            )
            
            pm = self.prices - self.trend_values
            p_list, s = SeasonalityAnalyzer.calculate_seasonality(pm, peaks, size=params['seasonality_size'])
            
            SeasonalityAnalyzer.print_seasonality_table(s, peaks, max_rows=15)
            
            # Calculate residuals
            temp = s[:len(pm), :]
            self.residuals = pm[:, None] - temp
            
            # Store for plotting
            self.amp = amp
            self.freq = freq
            self.peaks = peaks
            self.s = s
        
        self.run_in_thread(_analyze)
    
    def run_hurst_analysis(self):
        """Calculate Hurst exponent."""
        if not self.check_data_loaded():
            return
        
        # Parameter dialog
        params_spec = [
            {
                'name': 'max_n',
                'label': 'Maximum Window Size (max_n)',
                'type': 'int',
                'default': 32,
                'min': 8,
                'max': 256,
                'help': 'Maximum window size for R/S analysis. The algorithm will use windows of size max_n, max_n/2, max_n/4, etc. Should be a power of 2.'
            },
            {
                'name': 'max_groups',
                'label': 'Maximum Groups',
                'type': 'int',
                'default': 8,
                'min': 4,
                'max': 16,
                'help': 'Number of window sizes to test. More groups = more precise Hurst calculation but slower. The minimum window size will be max_n/max_groups.'
            }
        ]
        
        dialog = ParameterDialog(self.root, "Hurst Exponent Parameters", params_spec)
        
        if dialog.result is None:
            return
        
        params = dialog.result
        
        def _analyze():
            hurst = HurstAnalyzer.analyze(self.prices, params['max_n'], params['max_groups'])
            if hurst:
                interpretation = ""
                if hurst < 0.5:
                    interpretation = "Anti-persistent (mean-reverting)"
                elif hurst > 0.5:
                    interpretation = "Persistent (trending)"
                else:
                    interpretation = "Random walk"
                
                messagebox.showinfo(
                    "Hurst Exponent", 
                    f"Hurst Exponent: {hurst:.6f}\n\nInterpretation: {interpretation}\n\n"
                    f"H < 0.5: Anti-persistent (mean-reverting)\n"
                    f"H = 0.5: Random walk\n"
                    f"H > 0.5: Persistent (trending)"
                )
        
        self.run_in_thread(_analyze)
    
    def run_autocorrelation(self):
        """Run autocorrelation analysis."""
        if not self.check_data_loaded():
            return
        
        # Parameter dialog
        params_spec = [
            {
                'name': 'max_lag',
                'label': 'Maximum Lag',
                'type': 'int',
                'default': 3,
                'min': 1,
                'max': 50,
                'help': 'Maximum number of lags to calculate. Higher values show longer-term correlations but may be less reliable with limited data.'
            },
            {
                'name': 'analyze_residuals',
                'label': 'Analyze Residuals',
                'type': 'bool',
                'default': True,
                'help': 'If checked, will also analyze autocorrelation of residuals (requires FFT analysis to be run first).'
            }
        ]
        
        dialog = ParameterDialog(self.root, "Autocorrelation Parameters", params_spec)
        
        if dialog.result is None:
            return
        
        params = dialog.result
        
        def _analyze():
            print("\n" + "="*70)
            print("AUTOCORRELATION ANALYSIS")
            print("="*70)
            
            print("\n--- Prices ---")
            AutocorrelationAnalyzer.calculate(self.prices, max_lag=params['max_lag'])
            
            if params['analyze_residuals']:
                if self.residuals is not None:
                    print("\n--- Residuals (Peak 1) ---")
                    AutocorrelationAnalyzer.calculate(self.residuals[:, 0], max_lag=params['max_lag'])
                    
                    if self.residuals.shape[1] > 1:
                        print("\n--- Residuals (Peak 2) ---")
                        AutocorrelationAnalyzer.calculate(self.residuals[:, 1], max_lag=params['max_lag'])
                else:
                    print("\n⚠️  Run FFT Analysis first to calculate residuals")
        
        self.run_in_thread(_analyze)
    
    def run_moving_averages(self):
        """Calculate moving averages."""
        if not self.check_data_loaded():
            return
        
        # Parameter dialog
        params_spec = [
            {
                'name': 'window1',
                'label': 'First Moving Average Window',
                'type': 'int',
                'default': 20,
                'min': 2,
                'max': 100,
                'help': 'Window size for the first (short-term) moving average. Common values: 5, 10, 20.'
            },
            {
                'name': 'window2',
                'label': 'Second Moving Average Window',
                'type': 'int',
                'default': 50,
                'min': 2,
                'max': 200,
                'help': 'Window size for the second (long-term) moving average. Should be larger than the first. Common values: 50, 100, 200.'
            }
        ]
        
        dialog = ParameterDialog(self.root, "Moving Average Parameters", params_spec)
        
        if dialog.result is None:
            return
        
        params = dialog.result
        
        if params['window2'] <= params['window1']:
            messagebox.showwarning(
                "Invalid Parameters",
                "Second window size should be larger than the first window size."
            )
            return
        
        def _calculate():
            self.ma20 = MovingAverageAnalyzer.calculate(self.prices, params['window1'])
            self.ma50 = MovingAverageAnalyzer.calculate(self.prices, params['window2'])
            
            print("\n✅ Moving averages calculated!")
            print(f"   MA({params['window1']}): {np.nansum(~np.isnan(self.ma20))} valid values")
            print(f"   MA({params['window2']}): {np.nansum(~np.isnan(self.ma50))} valid values")
        
        self.run_in_thread(_calculate)
    
    def run_atr_analysis(self):
        """Calculate ATR."""
        # Parameter dialog
        params_spec = [
            {
                'name': 'size',
                'label': 'Window Size',
                'type': 'int',
                'default': 50,
                'min': 10,
                'max': 200,
                'help': 'Number of recent periods to use for ATR calculation. Common values: 14 (standard), 20, 50. Larger windows provide smoother but less responsive indicators.'
            }
        ]
        
        dialog = ParameterDialog(self.root, "ATR Parameters", params_spec)
        
        if dialog.result is None:
            return
        
        params = dialog.result
        
        def _calculate():
            try:
                df_csv = pd.read_csv(self.csv_path.get())
                df_csv = df_csv.rename(columns={
                    "Price": "price",
                    "High": "high",
                    "Low": "low",
                    "Open": "open"
                })
                df_csv = df_csv[["open", "high", "low", "price"]]
                
                for c in ["open", "high", "low", "price"]:
                    df_csv[c] = (
                        df_csv[c]
                        .astype(str)
                        .str.replace(",", "", regex=False)
                        .astype(float)
                    )
                
                ATRAnalyzer.calculate(
                    df_csv,
                    high_col="high",
                    low_col="low",
                    close_col="price",
                    price_col="price",
                    size=params['size']
                )
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load CSV for ATR:\n{str(e)}")
        
        self.run_in_thread(_calculate)
    
    # ========================================================================
    # VISUALIZATION FUNCTIONS
    # ========================================================================
    
    def plot_timeseries(self):
        """Plot timeseries with trendlines."""
        if not self.check_data_loaded():
            return
        
        if self.trend_values is None:
            messagebox.showinfo("Info", "Running trend analysis first...")
            trend_results = TrendAnalyzer.calculate_ranges_trend(self.prices, self.ranges)
            slopes_intercepts = np.array([(r['slope'], r['intercept']) for r in trend_results])
            self.trend_values = TrendAnalyzer.calculate_trendline_values(slopes_intercepts, self.ranges)
        
        def _plot():
            Visualizer.plot_timeseries_with_trendlines(
                self.prices, self.dates, self.global_times, self.trend_values, self.ranges
            )
        
        self.run_plot_in_main_thread(_plot)
    
    def plot_fft(self):
        """Plot FFT spectrum."""
        if not self.check_data_loaded():
            return
        
        if not hasattr(self, 'amp'):
            messagebox.showinfo("Info", "Running FFT analysis first...")
            # Run FFT analysis first, then plot
            def _run_and_plot():
                # Calculate FFT
                if self.trend_values is None:
                    trend_results = TrendAnalyzer.calculate_ranges_trend(self.prices, self.ranges)
                    slopes_intercepts = np.array([(r['slope'], r['intercept']) for r in trend_results])
                    self.trend_values = TrendAnalyzer.calculate_trendline_values(slopes_intercepts, self.ranges)
                
                self.amp, self.freq, self.peaks = SeasonalityAnalyzer.calculate_fft_components(self.prices)
                
                # Now plot in main thread
                self.root.after(100, self.plot_fft)
            
            self.run_in_thread(_run_and_plot)
            return
        
        def _plot():
            k = np.arange(len(self.freq))
            Visualizer.plot_fft_spectrum(self.amp, k, self.peaks)
        
        self.run_plot_in_main_thread(_plot)
    
    def plot_seasonality(self):
        """Plot seasonality signals."""
        if not self.check_data_loaded():
            return
        
        if not hasattr(self, 's'):
            messagebox.showinfo("Info", "Running FFT analysis first...")
            # Run FFT analysis first, then plot
            def _run_and_plot():
                if self.trend_values is None:
                    trend_results = TrendAnalyzer.calculate_ranges_trend(self.prices, self.ranges)
                    slopes_intercepts = np.array([(r['slope'], r['intercept']) for r in trend_results])
                    self.trend_values = TrendAnalyzer.calculate_trendline_values(slopes_intercepts, self.ranges)
                
                amp, freq, peaks = SeasonalityAnalyzer.calculate_fft_components(self.prices)
                pm = self.prices - self.trend_values
                p_list, s = SeasonalityAnalyzer.calculate_seasonality(pm, peaks, size=300)
                
                self.amp = amp
                self.freq = freq
                self.peaks = peaks
                self.s = s
                
                # Now plot in main thread
                self.root.after(100, self.plot_seasonality)
            
            self.run_in_thread(_run_and_plot)
            return
        
        def _plot():
            Visualizer.plot_seasonality(self.s, self.peaks)
        
        self.run_plot_in_main_thread(_plot)
    
    def plot_residuals(self):
        """Plot residuals."""
        if not self.check_data_loaded():
            return
        
        if self.residuals is None:
            messagebox.showinfo("Info", "Running FFT analysis first...")
            # Run FFT analysis first, then plot
            def _run_and_plot():
                if self.trend_values is None:
                    trend_results = TrendAnalyzer.calculate_ranges_trend(self.prices, self.ranges)
                    slopes_intercepts = np.array([(r['slope'], r['intercept']) for r in trend_results])
                    self.trend_values = TrendAnalyzer.calculate_trendline_values(slopes_intercepts, self.ranges)
                
                amp, freq, peaks = SeasonalityAnalyzer.calculate_fft_components(self.prices)
                pm = self.prices - self.trend_values
                p_list, s = SeasonalityAnalyzer.calculate_seasonality(pm, peaks, size=300)
                
                temp = s[:len(pm), :]
                self.residuals = pm[:, None] - temp
                self.peaks = peaks
                
                # Now plot in main thread
                self.root.after(100, self.plot_residuals)
            
            self.run_in_thread(_run_and_plot)
            return
        
        def _plot():
            Visualizer.plot_residuals(self.residuals, self.peaks)
        
        self.run_plot_in_main_thread(_plot)
    
    def plot_differences(self):
        """Plot price differences."""
        if not self.check_data_loaded():
            return
        
        if self.diff is None:
            self.diff, self.pct_diff = DifferenceAnalyzer.calculate_differences(self.prices)
        
        def _plot():
            Visualizer.plot_differences(self.prices, self.diff, self.pct_diff)
        
        self.run_plot_in_main_thread(_plot)
    
    def plot_phase_space(self):
        """Plot phase space diagrams."""
        if not self.check_data_loaded():
            return
        
        if self.residuals is None or self.diff is None:
            messagebox.showinfo("Info", "Running required analyses first...")
            # Run analyses first, then plot
            def _run_and_plot():
                if self.trend_values is None:
                    trend_results = TrendAnalyzer.calculate_ranges_trend(self.prices, self.ranges)
                    slopes_intercepts = np.array([(r['slope'], r['intercept']) for r in trend_results])
                    self.trend_values = TrendAnalyzer.calculate_trendline_values(slopes_intercepts, self.ranges)
                
                amp, freq, peaks = SeasonalityAnalyzer.calculate_fft_components(self.prices)
                pm = self.prices - self.trend_values
                p_list, s = SeasonalityAnalyzer.calculate_seasonality(pm, peaks, size=300)
                
                temp = s[:len(pm), :]
                self.residuals = pm[:, None] - temp
                self.peaks = peaks
                
                if self.diff is None:
                    self.diff, self.pct_diff = DifferenceAnalyzer.calculate_differences(self.prices)
                
                # Now plot in main thread
                self.root.after(100, self.plot_phase_space)
            
            self.run_in_thread(_run_and_plot)
            return
        
        def _plot():
            Visualizer.plot_phase_smooth(self.residuals)
            # Small delay between plots to avoid conflicts
            self.root.after(500, lambda: Visualizer.plot_scatter_smooth(self.residuals, self.diff, "residual", "diff"))
        
        self.run_plot_in_main_thread(_plot)
    
    def plot_ma(self):
        """Plot moving averages."""
        if not self.check_data_loaded():
            return
        
        def _plot():
            self.ma20, self.ma50 = Visualizer.plot_moving_averages(self.prices)
        
        self.run_plot_in_main_thread(_plot)
    
    def plot_ma20_differences(self):
        """Plot first differences of MA(20)."""
        if not self.check_data_loaded():
            return
        
        # Calculate MA(20) if not already done
        if self.ma20 is None:
            self.ma20 = MovingAverageAnalyzer.calculate(self.prices, 20)
        
        def _plot():
            diff_ma20, pct_ma20 = DifferenceAnalyzer.calculate_differences(self.ma20)
            Visualizer.plot_differences(self.ma20, diff_ma20, pct_ma20, 
                                       title="First Differences of MA(20)")
        
        self.run_plot_in_main_thread(_plot)
    
    def plot_difference_distribution(self):
        """Plot distribution of first differences."""
        if not self.check_data_loaded():
            return
        
        if self.pct_diff is None:
            self.diff, self.pct_diff = DifferenceAnalyzer.calculate_differences(self.prices)
        
        # Parameter dialog
        params_spec = [
            {
                'name': 'num_bins',
                'label': 'Number of Bins',
                'type': 'int',
                'default': 7,
                'min': 3,
                'max': 20,
                'help': 'Number of bins/ranges for the histogram. More bins show finer distribution detail but may have sparse data per bin.'
            }
        ]
        
        dialog = ParameterDialog(self.root, "Distribution Parameters", params_spec)
        
        if dialog.result is None:
            return
        
        params = dialog.result
        
        def _plot():
            step = (self.pct_diff.max() - self.pct_diff.min()) / params['num_bins']
            Visualizer.plot_difference_distribution(self.pct_diff, step)
        
        self.run_plot_in_main_thread(_plot)
    
    def run(self):
        """Start the UI application."""
        self.root.mainloop()


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main entry point - Launch UI application."""
    app = TimeSeriesUI()
    app.run()


def main_cli():
    """Command-line interface version (original main function)."""
    
    print("\n" + "="*70)
    print("TIME SERIES ANALYSIS")
    print("="*70 + "\n")
    
    # Configuration
    excel_path = r"data.xlsx"  # Set your Excel file path here
    csv_path = r"data.csv"   # Set your CSV file path here
    
    ranges = [
        (0, 47),      # Range 1: 48 points
        (48, 101),    # Range 2: 54 points
        (102, 234),   # Range 3: 133 points
        (235, 298)    # Range 4: 64 points
    ]
    
    # ========================================================================
    # STEP 1: Load Data
    # ========================================================================
    print("📊 Loading data...")
    df = DataLoader.read_timeseries_excel(excel_path)
    
    dates = df["Date"].to_numpy()
    global_times = df["Global Time"].to_numpy()
    prices = df["Price"].to_numpy()
    
    DataLoader.print_data_summary(dates, global_times, prices, max_rows=10)
    
    # ========================================================================
    # STEP 2: Trend Analysis
    # ========================================================================
    print("📈 Analyzing trends...")
    trend_results = TrendAnalyzer.calculate_ranges_trend(prices, ranges)
    TrendAnalyzer.print_trend_results(trend_results)
    
    slopes_intercepts = np.array([(r['slope'], r['intercept']) for r in trend_results])
    trend_values = TrendAnalyzer.calculate_trendline_values(slopes_intercepts, ranges)
    
    Visualizer.plot_timeseries_with_trendlines(prices, dates, global_times, trend_values, ranges)
    
    # ========================================================================
    # STEP 3: Stationarity Test
    # ========================================================================
    print("🔍 Testing stationarity...")
    is_stationary = StationarityTest.test(prices)
    
    # ========================================================================
    # STEP 4: FFT & Seasonality
    # ========================================================================
    print("🌊 Analyzing seasonality (FFT)...")
    amp, freq, peaks = SeasonalityAnalyzer.calculate_fft_components(prices)
    
    k = np.arange(len(freq))
    Visualizer.plot_fft_spectrum(amp, k, peaks)
    
    pm = prices - trend_values
    p_list, s = SeasonalityAnalyzer.calculate_seasonality(pm, peaks, size=300)
    
    SeasonalityAnalyzer.print_seasonality_table(s, peaks, max_rows=10)
    Visualizer.plot_seasonality(s, peaks)
    
    # Calculate residuals
    temp = s[:len(pm), :]
    residuals = pm[:, None] - temp
    
    Visualizer.plot_residuals(residuals, peaks)
    
    # ========================================================================
    # STEP 5: Difference Analysis
    # ========================================================================
    print("📉 Analyzing differences...")
    diff, pct_diff = DifferenceAnalyzer.calculate_differences(prices)
    
    Visualizer.plot_differences(prices, diff, pct_diff)
    
    # Test stationarity of differences
    print("\n🔍 Testing stationarity of differences...")
    StationarityTest.test(diff)
    
    # Trust zones
    trust_range, pct_trust_range = DifferenceAnalyzer.calculate_trust_zones(diff, pct_diff)
    
    # Distribution
    step = (pct_diff.max() - pct_diff.min()) / 7
    Visualizer.plot_difference_distribution(pct_diff, step)
    
    # ========================================================================
    # STEP 6: Hurst Exponent
    # ========================================================================
    print("📊 Calculating Hurst exponent...")
    hurst = HurstAnalyzer.analyze(prices, 32, 8)
    
    # ========================================================================
    # STEP 7: Autocorrelation
    # ========================================================================
    print("🔗 Analyzing autocorrelation...")
    print("\n--- Prices ---")
    AutocorrelationAnalyzer.calculate(prices, max_lag=3)
    
    print("\n--- Residuals (Peak 1) ---")
    AutocorrelationAnalyzer.calculate(residuals[:, 0], max_lag=3)
    
    print("\n--- Residuals (Peak 2) ---")
    AutocorrelationAnalyzer.calculate(residuals[:, 1], max_lag=3)
    
    # ========================================================================
    # STEP 8: Phase Space Diagrams
    # ========================================================================
    print("🔄 Plotting phase space diagrams...")
    Visualizer.plot_phase_smooth(residuals)
    Visualizer.plot_scatter_smooth(residuals, diff, "residual", "diff")
    
    # ========================================================================
    # STEP 9: Moving Averages
    # ========================================================================
    print("📊 Calculating moving averages...")
    ma20, ma50 = Visualizer.plot_moving_averages(prices)
    
    # Analyze MA20 differences
    diff_ma20, pct_ma20 = DifferenceAnalyzer.calculate_differences(ma20)
    print("\n🔍 Testing stationarity of MA(20) differences...")
    StationarityTest.test(diff_ma20)
    
    # ========================================================================
    # STEP 10: ATR Analysis
    # ========================================================================
    print("💹 Calculating ATR...")
    
    # Load CSV data for ATR
    df_csv = pd.read_csv(csv_path)
    df_csv = df_csv.rename(columns={
        "Price": "price",
        "High": "high",
        "Low": "low",
        "Open": "open"
    })
    df_csv = df_csv[["open", "high", "low", "price"]]
    
    # Clean numeric columns
    for c in ["open", "high", "low", "price"]:
        df_csv[c] = (
            df_csv[c]
            .astype(str)
            .str.replace(",", "", regex=False)
            .astype(float)
        )
    
    atr_result = ATRAnalyzer.calculate(
        df_csv,
        high_col="high",
        low_col="low",
        close_col="price",
        price_col="price",
        size=50
    )
    
    print("\n" + "="*70)
    print("✅ ANALYSIS COMPLETE")
    print("="*70)
    print("\n⚠️  All plots are open. Close all plot windows to exit the program.")
    print("="*70 + "\n")
    
    # Keep all plots open until user closes them
    plt.show()


if __name__ == "__main__":
    main()  # GUI mode
    #main_cli()  # CLI mode
    
    



