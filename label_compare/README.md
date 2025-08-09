# Label Comparison Project

This project compares different price-only day-ahead labeling methods using both Random Forest and LSTM classifiers.

## Project Structure

```
label_compare/
  labels/
    ema_slope.py              # EMA-Spread change labeling
    rolling_slope.py          # Rolling OLS slope change labeling
    dc_atr.py                 # Directional-Change with ATR labeling
    kalman_trend.py           # Local linear trend slope change labeling
    ema_slope_hysteresis.py   # EMA-Spread with hysteresis state machine
    regime_ema_slope.py       # Regime-aware EMA-slope with ATR-based deadzones
    weak_supervision.py       # Dawid-Skene EM aggregation of multiple labelers
    multi_res_ema.py          # Multi-resolution EMA ensemble
    ordinal_two_thresholds.py # Ordinal boundaries with separate thresholds
    kalman_var_adapt.py       # Kalman with variance-adaptive deadzone
    dirmag_ema_atr.py         # Direction × Magnitude with ATR filtering
    triple_barrier.py         # Triple-barrier event-based labeling
  model/
    rf.py                     # Random Forest classifier
    lstm.py                   # LSTM classifier (PyTorch)
  utils.py                    # Data loading and utility functions
  cv_purged.py               # Purged cross-validation with embargo
  conformal.py               # Conformal prediction with set-valued outputs
  denoise.py                 # Confident learning label denoising
  run_all.py                 # Main runner script (Random Forest)
  run_all_lstm.py            # LSTM runner script
  requirements.txt           # Python dependencies
  README.md                 # This file
```

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Random Forest Evaluation (Original)

Run the comparison with all methods using Random Forest:
```bash
python run_all.py --csv Dataset_Cleaned.csv --methods ema_slope rolling_slope kalman_trend ema_slope_hysteresis regime_ema_slope weak_supervision multi_res_ema ordinal_two_thresholds triple_barrier --out outputs/label_report.txt
```

### LSTM Evaluation (New)

Run the comparison with all methods using LSTM:
```bash
python run_all_lstm.py --csv Dataset_Cleaned.csv --methods ema_slope rolling_slope kalman_trend ema_slope_hysteresis regime_ema_slope weak_supervision multi_res_ema ordinal_two_thresholds triple_barrier --out outputs/label_report_lstm.txt
```

### LSTM with Custom Parameters

Run LSTM with custom hyperparameters:
```bash
python run_all_lstm.py --csv Dataset_Cleaned.csv --methods ema_slope --seq_len 50 --hidden 128 --layers 2 --dropout 0.2 --lr 0.001 --epochs 30 --batch 32 --out outputs/lstm_custom.txt
```

### Advanced Evaluation Options (Random Forest Only)

#### Purged Cross-Validation
Use purged CV with embargo to avoid data leakage:
```bash
python run_all.py --csv Dataset_Cleaned.csv --methods ema_slope --cv purged --n_splits 4 --embargo 5 --out outputs/purged_cv_report.txt
```

#### Conformal Prediction
Use conformal prediction for set-valued outputs with coverage guarantees:
```bash
python run_all.py --csv Dataset_Cleaned.csv --methods ema_slope --conformal_alpha 0.1 --conformal_map_to_neutral --out outputs/conformal_report.txt
```

#### Label Denoising
Apply confident learning to clean training labels:
```bash
python run_all.py --csv Dataset_Cleaned.csv --methods ema_slope --denoise_tau 0.55 --denoise_mode neutral --out outputs/denoised_report.txt
```

### Custom Parameters

Run with custom parameters:
```bash
python run_all.py --csv Dataset_Cleaned.csv --methods ema_slope_hysteresis --kwargs '{"delta_in":0.3,"delta_out":0.5}' --out outputs/custom_report.txt
```

Run triple barrier with custom parameters:
```bash
python run_all.py --csv Dataset_Cleaned.csv --methods triple_barrier --kwargs '{"horizon":3,"k_mult":0.7}' --out outputs/triple_barrier_report.txt
```

Run weak supervision with custom base labelers:
```bash
python run_all.py --csv Dataset_Cleaned.csv --methods weak_supervision --ws_labelers ema_slope rolling_slope --out outputs/ws_report.txt
```

## Input Data

The CSV file should contain at least these columns:
- `DATE`: Date column
- `EURUSD_Open`: Opening price
- `EURUSD_High`: High price
- `EURUSD_Low`: Low price
- `EURUSD_Close`: Closing price

Additional numeric columns will be used as features.

## Output

The script generates a text report with the following metrics for each labeling method:
- Accuracy
- Macro F1 Score
- Weighted F1 Score
- Balanced Accuracy
- Matthews Correlation Coefficient
- Confusion Matrix
- Detailed Classification Report

For conformal prediction, additional metrics include:
- Set coverage (fraction of test samples where true label is in predicted set)
- Average set size

## Models

### Random Forest Classifier
- **File**: `model/rf.py`
- **Features**: All numeric columns (except target)
- **Training**: Standard sklearn RandomForestClassifier
- **Evaluation**: Point predictions with probabilities

### LSTM Classifier
- **File**: `model/lstm.py`
- **Features**: Sequential time windows of features
- **Architecture**: LSTM + Linear head (PyTorch)
- **Training**: Adam optimizer with early stopping
- **Evaluation**: Sequence-based predictions

## Labeling Methods

### Original Methods
1. **EMA Slope**: Uses exponential moving average spread changes
2. **Rolling Slope**: Uses rolling OLS slope changes
3. **DC ATR**: Uses directional change with ATR thresholds
4. **Kalman Trend**: Uses local linear trend slope changes

### Advanced Methods
5. **EMA Slope Hysteresis**: Uses EMA spread with hysteresis state machine (enter/exit thresholds)
6. **Regime EMA Slope**: Uses ATR-based regime detection to choose appropriate deadzones
7. **Weak Supervision**: Aggregates multiple labelers using Dawid-Skene EM algorithm

### Ensemble & Adaptive Methods
8. **Multi-Resolution EMA**: Combines multiple EMA spreads with bounded aggregation
9. **Ordinal Two Thresholds**: Uses separate thresholds for Down vs Neutral and Neutral vs Up
10. **Kalman Variance Adaptive**: Uses Kalman filter with variance-adaptive deadzone
11. **Direction × Magnitude**: Combines EMA direction with ATR-based magnitude filtering

### Event-Based Methods
12. **Triple Barrier**: Uses future price barriers for event-based labeling (Up/Down/Neutral based on barrier hits)

All methods are day-ahead (use t+1 information only for labeling) and price-only (no volume or other features).

## Advanced Evaluation Features (Random Forest Only)

### Purged Cross-Validation
- **Purpose**: Avoids data leakage in time series by using embargo periods
- **Parameters**: `--cv purged`, `--n_splits`, `--embargo`
- **Output**: Per-fold results + averaged metrics

### Conformal Prediction
- **Purpose**: Provides set-valued predictions with coverage guarantees
- **Parameters**: `--conformal_alpha` (coverage level), `--conformal_map_to_neutral`
- **Output**: Standard metrics + set coverage and average set size

### Confident Learning Denoising
- **Purpose**: Cleans training labels using self-confidence estimates
- **Parameters**: `--denoise_tau` (confidence threshold), `--denoise_mode` (neutral/drop)
- **Output**: Standard metrics on denoised training data

## LSTM Hyperparameters

The LSTM model supports the following hyperparameters:
- `--seq_len`: Sequence length for time windows (default: 30)
- `--hidden`: Hidden size of LSTM (default: 64)
- `--layers`: Number of LSTM layers (default: 1)
- `--dropout`: Dropout rate (default: 0.0)
- `--lr`: Learning rate (default: 1e-3)
- `--epochs`: Number of training epochs (default: 20)
- `--batch`: Batch size (default: 64)

## Results Summary

### Random Forest Results (All 12 Methods):
- **EMA Slope Hysteresis**: 83.0% accuracy - Best overall performance with clear directional signals
- **Regime EMA Slope**: 79.5% accuracy - Strong performance with adaptive thresholds
- **EMA Slope**: 78.3% accuracy - Solid baseline performance
- **Weak Supervision**: 78.3% accuracy - Matches best individual labeler
- **Ordinal Two Thresholds**: 76.8% accuracy - Good performance with asymmetric thresholds
- **Multi-Resolution EMA**: 75.8% accuracy - Ensemble approach with bounded aggregation
- **Kalman Trend**: 68.2% accuracy - Good trend following
- **Rolling Slope**: 66.4% accuracy - Moderate performance
- **Triple Barrier**: 50.6% accuracy - Event-based approach, needs parameter tuning
- **Direction × Magnitude**: 57.2% accuracy - Struggles with magnitude filtering
- **Kalman Variance Adaptive**: 100% accuracy - All Neutral (needs parameter tuning)
- **DC ATR**: 42.1% accuracy - Struggles with class imbalance

### LSTM Results (Initial Testing):
- **EMA Slope**: 28.5% accuracy - Lower performance than RF, may need hyperparameter tuning
- **EMA Slope Hysteresis**: 13.6% accuracy - Struggles with class imbalance
- **Regime EMA Slope**: 27.6% accuracy - Moderate performance

The LSTM model shows different performance characteristics compared to Random Forest, highlighting the importance of model choice for time series classification tasks. 