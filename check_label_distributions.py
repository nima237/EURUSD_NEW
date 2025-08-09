#!/usr/bin/env python3
"""Quick script to check label distributions after improvements"""

import pandas as pd
import numpy as np
import sys
import os

# Add label_compare to path
sys.path.append('label_compare')

def check_label_distribution(method_name):
    """Check label distribution for a specific method"""
    try:
        # Import the specific labeler
        import importlib
        labeler_module = importlib.import_module(f"labels.{method_name}")
        
        # Load dataset
        df = pd.read_csv('Dataset_Cleaned.csv')
        df['DATE'] = pd.to_datetime(df['DATE'])
        df = df.sort_values('DATE').set_index('DATE')
        
        # Generate labels
        labels = labeler_module.build_labels(df)
        
        # Get distribution
        dist = labels.value_counts().sort_index()
        total = len(labels.dropna())
        
        print(f"\n=== {method_name.upper()} ===")
        print(f"Total samples: {total}")
        for cls, count in dist.items():
            pct = (count / total) * 100
            print(f"  Class {cls}: {count:4d} ({pct:5.1f}%)")
        
        # Check balance
        min_pct = min(dist.values) / total * 100
        max_pct = max(dist.values) / total * 100
        balance_ratio = max_pct / min_pct
        print(f"  Balance ratio (max/min): {balance_ratio:.2f}")
        
        return dist.to_dict()
        
    except Exception as e:
        print(f"\n=== {method_name.upper()} ===")
        print(f"ERROR: {str(e)}")
        return None

if __name__ == "__main__":
    methods = [
        'triple_barrier',
        'rolling_slope', 
        'multi_res_ema',
        'ema_slope',
        'weak_supervision',
        'kalman_trend',
        'ema_slope_hysteresis',
        'regime_ema_slope',
        'ordinal_two_thresholds',
        # New price-based methods
        'attention_historical_patterns',
        'price_momentum_classifier', 
        'price_gap_continuation',
        'daily_range_breakout',
        'price_acceleration_detector',
        'intraday_range_classifier'
    ]
    
    print("🔍 CHECKING IMPROVED LABEL DISTRIBUTIONS")
    print("=" * 50)
    
    results = {}
    for method in methods:
        results[method] = check_label_distribution(method)
    
    print("\n" + "=" * 50)
    print("📊 SUMMARY")
    print("=" * 50)
    
    for method, dist in results.items():
        if dist is not None:
            total = sum(dist.values())
            neutral_pct = (dist.get(1, 0) / total) * 100
            print(f"{method:20s}: {neutral_pct:5.1f}% neutral")