#!/usr/bin/env python3
"""Debug triple_barrier method to understand why it fails"""

import pandas as pd
import numpy as np
import sys
import matplotlib.pyplot as plt

# Add label_compare to path
sys.path.append('label_compare')
from labels.triple_barrier import build_labels

def debug_triple_barrier():
    """Debug the triple_barrier method"""
    print("🔍 DEBUGGING TRIPLE BARRIER METHOD")
    print("=" * 50)
    
    # Load dataset
    df = pd.read_csv('Dataset_Cleaned.csv')
    df['DATE'] = pd.to_datetime(df['DATE'])
    df = df.sort_values('DATE').set_index('DATE')
    
    print(f"Dataset shape: {df.shape}")
    print(f"Date range: {df.index.min()} to {df.index.max()}")
    
    # Test different k_mult values
    k_values = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
    horizons = [1, 2, 3, 5]
    
    print("\n📊 TESTING DIFFERENT PARAMETERS:")
    print("=" * 50)
    
    best_config = None
    best_balance = float('inf')
    
    for k in k_values:
        for h in horizons:
            try:
                labels = build_labels(df, k_mult=k, horizon=h)
                dist = labels.value_counts().sort_index()
                total = len(labels.dropna())
                
                if len(dist) < 3:
                    continue
                    
                # Calculate balance ratio
                min_count = min(dist.values)
                max_count = max(dist.values)
                balance_ratio = max_count / min_count if min_count > 0 else float('inf')
                
                # Calculate neutral percentage
                neutral_pct = (dist.get(1, 0) / total) * 100
                
                print(f"k_mult={k:.1f}, horizon={h}: ", end="")
                for cls, count in dist.items():
                    pct = (count / total) * 100
                    print(f"C{cls}={pct:.1f}% ", end="")
                print(f"| Balance={balance_ratio:.2f} | Neutral={neutral_pct:.1f}%")
                
                # Look for good balance (ratio < 2.0) and reasonable neutral (20-40%)
                if balance_ratio < best_balance and 20 <= neutral_pct <= 40:
                    best_balance = balance_ratio
                    best_config = (k, h, dist.to_dict())
                    
            except Exception as e:
                print(f"k_mult={k:.1f}, horizon={h}: ERROR - {e}")
    
    if best_config:
        k, h, dist = best_config
        print(f"\n🏆 BEST CONFIG: k_mult={k:.1f}, horizon={h}")
        print(f"Distribution: {dist}")
        print(f"Balance ratio: {best_balance:.2f}")
    else:
        print("\n❌ NO GOOD CONFIGURATION FOUND")
    
    # Analyze the current configuration in detail
    print(f"\n🔬 DETAILED ANALYSIS OF CURRENT CONFIG (k=0.3, h=3):")
    print("=" * 50)
    
    labels = build_labels(df, k_mult=0.3, horizon=3)
    
    # Check for patterns
    c = df['EURUSD_Close'].astype(float)
    hl = df["EURUSD_High"] - df["EURUSD_Low"]
    hc = (df["EURUSD_High"] - df['EURUSD_Close'].shift(1)).abs()
    lc = (df["EURUSD_Low"] - df['EURUSD_Close'].shift(1)).abs()
    tr = pd.concat([hl,hc,lc], axis=1).max(axis=1)
    atr = tr.ewm(span=14, adjust=False).mean().shift(1)
    
    upper = c + 0.3 * atr
    lower = c - 0.3 * atr
    barrier_width = upper - lower
    
    print(f"ATR statistics:")
    print(f"  Mean: {atr.mean():.6f}")
    print(f"  Std:  {atr.std():.6f}")
    print(f"  Min:  {atr.min():.6f}")
    print(f"  Max:  {atr.max():.6f}")
    
    print(f"\nBarrier width (k=0.3):")
    print(f"  Mean: {barrier_width.mean():.6f}")
    print(f"  Std:  {barrier_width.std():.6f}")
    print(f"  Min:  {barrier_width.min():.6f}")
    print(f"  Max:  {barrier_width.max():.6f}")
    
    # Check price movement vs barriers
    price_range = df['EURUSD_High'] - df['EURUSD_Low']
    print(f"\nDaily price range:")
    print(f"  Mean: {price_range.mean():.6f}")
    print(f"  Std:  {price_range.std():.6f}")
    print(f"  Min:  {price_range.min():.6f}")
    print(f"  Max:  {price_range.max():.6f}")
    
    # Compare barrier width to price movement
    ratio = barrier_width / price_range
    print(f"\nBarrier width / Daily range ratio:")
    print(f"  Mean: {ratio.mean():.2f}")
    print(f"  Median: {ratio.median():.2f}")
    print(f"  < 1.0: {(ratio < 1.0).sum()} samples ({(ratio < 1.0).mean()*100:.1f}%)")
    print(f"  < 0.5: {(ratio < 0.5).sum()} samples ({(ratio < 0.5).mean()*100:.1f}%)")
    
    # Check label transitions
    label_changes = (labels != labels.shift(1)).sum()
    print(f"\nLabel transitions: {label_changes} ({label_changes/len(labels)*100:.1f}%)")
    
    # Check if barriers are too tight or too loose
    if ratio.mean() > 2.0:
        print("\n⚠️  DIAGNOSIS: Barriers are too WIDE - price rarely hits them")
        print("   SOLUTION: Reduce k_mult further (try 0.1-0.2)")
    elif ratio.mean() < 0.5:
        print("\n⚠️  DIAGNOSIS: Barriers are too TIGHT - price hits them too often")
        print("   SOLUTION: Increase k_mult (try 0.4-0.6)")
    else:
        print("\n✅ DIAGNOSIS: Barrier width seems reasonable")
        print("   Issue might be in the labeling logic or temporal alignment")
    
    return best_config

if __name__ == "__main__":
    debug_triple_barrier()