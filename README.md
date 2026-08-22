# Time Series Analyst

A general-purpose toolkit for analyzing any financial or numeric time series data. Comes with a graphical interface and supports multiple analysis methods out of the box.

## What it does

Load your own Excel or CSV file and run any combination of:

- **Trend analysis** — linear regression over user-defined index ranges
- **Stationarity test** — compares mean and standard deviation across halves
- **FFT / Seasonality** — detects dominant frequency components
- **Difference analysis** — absolute and percentage changes, trust zones (Value at Risk)
- **Hurst exponent** — measures long-term memory / persistence
- **Autocorrelation** — lag-based correlation analysis
- **Moving averages** — MA(20) and MA(50)
- **ATR (Average True Range)** — volatility classification
- **Phase space diagrams** — residual and scatter plots

## Setup

```bash
pip install -r requirements.txt
```

## Usage

Run the GUI:
```bash
python analysis.py
```

In the interface:
1. Browse and select your **Excel file** (must have `Date`, `Global Time`, `Price` columns)
2. Browse and select your **CSV file** (must have `High`, `Low`, `Open`, `Price` columns) — needed for ATR only
3. Click **Load Data**, then run any analysis from the menu

## Data format

**Excel file** (for main analysis):

| Date | Global Time | Price |
|------|-------------|-------|
| 01-01-2020 | 1 | 3050.50 |

**CSV file** (for ATR only):

| Open | High | Low | Price |
|------|------|-----|-------|
| 3000 | 3100 | 2950 | 3050 |

## Requirements

- Python 3.7+
- numpy, pandas, scipy, matplotlib, openpyxl

## License

MIT
