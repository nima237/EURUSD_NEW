# Label Generation Summary

## Generated File
- **File**: `dataset_with_all_labels.csv`
- **Size**: ~2.7 MB
- **Rows**: 3,552 (from 2011-01-03 to 2024-09-05)
- **Columns**: 97 (88 original + 9 label columns)

## Available Labels

The following 9 labeling methods have been applied to the dataset, each in a separate column:

### 1. EMA Slope (`label_ema_slope`)
- **Distribution**: 0: 33.42%, 1: 33.39%, 2: 33.19%
- **Method**: Exponential Moving Average slope-based labeling
- **Values**: 0=Down, 1=Neutral, 2=Up

### 2. EMA Slope Hysteresis (`label_ema_slope_hysteresis`)
- **Distribution**: 0: 42.82%, 1: 14.22%, 2: 42.96%
- **Method**: Hysteresis version of EMA-slope with different entry/exit thresholds
- **Values**: 0=Down, 1=Neutral, 2=Up

### 3. Triple Barrier (`label_triple_barrier`)
- **Distribution**: 0: 8.87%, 1: 82.52%, 2: 8.61%
- **Method**: Triple barrier method using ATR-based upper/lower bounds
- **Values**: 0=Down, 1=Neutral, 2=Up

### 4. Rolling Slope (`label_rolling_slope`)
- **Distribution**: 0: 31.17%, 1: 36.29%, 2: 32.55%
- **Method**: Rolling slope-based labeling
- **Values**: 0=Down, 1=Neutral, 2=Up

### 5. Weak Supervision (`label_weak_supervision`)
- **Distribution**: 0: 30.01%, 1: 40.03%, 2: 29.95%
- **Method**: Weak supervision labeling approach
- **Values**: 0=Down, 1=Neutral, 2=Up

### 6. Multi-Resolution EMA (`label_multi_res_ema`)
- **Distribution**: 0: 24.97%, 1: 49.47%, 2: 25.56%
- **Method**: Multi-resolution exponential moving average
- **Values**: 0=Down, 1=Neutral, 2=Up

### 7. Ordinal Two Thresholds (`label_ordinal_two_thresholds`)
- **Distribution**: 0: 31.53%, 1: 33.56%, 2: 34.91%
- **Method**: Ordinal labeling with two thresholds
- **Values**: 0=Down, 1=Neutral, 2=Up

### 8. Regime EMA Slope (`label_regime_ema_slope`)
- **Distribution**: 0: 36.71%, 1: 26.94%, 2: 36.35%
- **Method**: Regime-based EMA slope labeling
- **Values**: 0=Down, 1=Neutral, 2=Up

### 9. Kalman Trend (`label_kalman_trend`)
- **Distribution**: 0: 35.02%, 1: 29.98%, 2: 34.99%
- **Method**: Kalman filter-based trend labeling
- **Values**: 0=Down, 1=Neutral, 2=Up

## File Structure

The CSV file contains:
- All original columns from `Dataset_Cleaned.csv`
- 9 additional label columns (prefixed with `label_`)
- Date index for easy time series analysis

## Usage

You can now:
1. Open the file in Excel or any CSV viewer
2. Compare different labeling methods
3. Analyze label distributions and correlations
4. Use for machine learning model training with different labeling approaches

## Notes

- All labels use the same encoding: 0=Down, 1=Neutral, 2=Up
- The dataset covers over 13 years of EURUSD data
- Each labeling method has different characteristics and may be suitable for different trading strategies 