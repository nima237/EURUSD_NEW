import pandas as pd
import numpy as np
import sys
import os

# Add the current directory to the path so we can import the labels
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import all labeling functions
from labels.ema_slope import build_labels as ema_slope_labels
from labels.ema_slope_hysteresis import build_labels as ema_slope_hysteresis_labels
from labels.triple_barrier import build_labels as triple_barrier_labels
from labels.rolling_slope import build_labels as rolling_slope_labels
from labels.weak_supervision import build_labels as weak_supervision_labels
from labels.multi_res_ema import build_labels as multi_res_ema_labels
from labels.ordinal_two_thresholds import build_labels as ordinal_two_thresholds_labels
from labels.regime_ema_slope import build_labels as regime_ema_slope_labels
from labels.kalman_trend import build_labels as kalman_trend_labels
from labels.attention_historical_patterns import build_labels as attention_historical_patterns_labels
from labels.price_momentum_classifier import build_labels as price_momentum_classifier_labels
from labels.price_gap_continuation import build_labels as price_gap_continuation_labels
from labels.daily_range_breakout import build_labels as daily_range_breakout_labels
from labels.price_acceleration_detector import build_labels as price_acceleration_detector_labels
from labels.intraday_range_classifier import build_labels as intraday_range_classifier_labels

def generate_all_labels():
    """Generate all available labels and save to CSV"""
    
    print("Loading dataset...")
    # Load the dataset
    df = pd.read_csv('../Dataset_Cleaned.csv')
    df['DATE'] = pd.to_datetime(df['DATE'])
    df.set_index('DATE', inplace=True)
    
    print(f"Dataset loaded with {len(df)} rows and {len(df.columns)} columns")
    print(f"Date range: {df.index.min()} to {df.index.max()}")
    
    # Dictionary to store all labels
    all_labels = {}
    
    # Define label configurations
    label_configs = {
        'ema_slope': {'func': ema_slope_labels, 'params': {}},
        'ema_slope_hysteresis': {'func': ema_slope_hysteresis_labels, 'params': {}},
        'triple_barrier': {'func': triple_barrier_labels, 'params': {}},
        'rolling_slope': {'func': rolling_slope_labels, 'params': {}},
        'weak_supervision': {'func': weak_supervision_labels, 'params': {}},
        'multi_res_ema': {'func': multi_res_ema_labels, 'params': {}},
        'ordinal_two_thresholds': {'func': ordinal_two_thresholds_labels, 'params': {}},
        'regime_ema_slope': {'func': regime_ema_slope_labels, 'params': {}},
        'kalman_trend': {'func': kalman_trend_labels, 'params': {}},
        'attention_historical_patterns': {'func': attention_historical_patterns_labels, 'params': {}},
        'price_momentum_classifier': {'func': price_momentum_classifier_labels, 'params': {}},
        'price_gap_continuation': {'func': price_gap_continuation_labels, 'params': {}},
        'daily_range_breakout': {'func': daily_range_breakout_labels, 'params': {}},
        'price_acceleration_detector': {'func': price_acceleration_detector_labels, 'params': {}},
        'intraday_range_classifier': {'func': intraday_range_classifier_labels, 'params': {}},
    }
    
    # Generate each label
    for label_name, config in label_configs.items():
        try:
            print(f"Generating {label_name}...")
            label_series = config['func'](df, **config['params'])
            all_labels[label_name] = label_series
            print(f"  ✓ {label_name} generated successfully")
            print(f"  - Label distribution: {label_series.value_counts().to_dict()}")
            
        except Exception as e:
            print(f"  ✗ Error generating {label_name}: {str(e)}")
            # Create a series of NaN values for failed labels
            all_labels[label_name] = pd.Series([np.nan] * len(df), index=df.index, name=label_name)
    
    # Create the final dataframe with all labels
    print("\nCreating final dataset with all labels...")
    
    # Start with the original data
    result_df = df.copy()
    
    # Add each label as a separate column
    for label_name, label_series in all_labels.items():
        result_df[f'label_{label_name}'] = label_series
    
    # Save to CSV
    output_file = '../dataset_with_all_labels.csv'
    print(f"Saving to {output_file}...")
    result_df.to_csv(output_file)
    
    print(f"\n✓ Successfully saved dataset with all labels to {output_file}")
    print(f"Dataset shape: {result_df.shape}")
    print(f"Label columns: {[col for col in result_df.columns if col.startswith('label_')]}")
    
    # Print summary statistics for each label
    print("\nLabel Summary:")
    print("-" * 50)
    for col in result_df.columns:
        if col.startswith('label_'):
            label_name = col.replace('label_', '')
            label_counts = result_df[col].value_counts()
            print(f"{label_name}:")
            for value, count in label_counts.items():
                percentage = (count / len(result_df)) * 100
                print(f"  {value}: {count} ({percentage:.2f}%)")
            print()

if __name__ == "__main__":
    generate_all_labels() 