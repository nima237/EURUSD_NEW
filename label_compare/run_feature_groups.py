#!/usr/bin/env python3
"""
Script to run Simple TFT experiments with different feature groups:
1. Price + Technical (47 features)
2. Price + Fundamental (31 features)  
3. Price + News Sentiment (20 features)
"""

import sys
import os
sys.path.append('.')

import pandas as pd
import numpy as np
from data_feature_groups import load_feature_group_data
from data_ts import load_data
from run_transformers import main as run_main
import argparse

def run_feature_group_experiment(feature_group, csv_path, labeler='weak_supervision', 
                                seq_len=45, d_model=128, n_heads=4, n_layers=2, 
                                dropout=0.1, batch_size=32, lr=1e-3, epochs=30, 
                                patience=12, label_smoothing=0.02, ce_class_weights='auto'):
    """
    Run experiment for a specific feature group
    """
    print(f"\n{'='*60}")
    print(f"EXPERIMENT: {feature_group.upper()}")
    print(f"{'='*60}")
    
    # Load data with specific feature group
    df = load_feature_group_data(csv_path, feature_group)
    
    # Create labels
    X, y = load_data(csv_path, labeler=labeler)
    
    print(f"Data shape: {df.shape}")
    print(f"Labels shape: {y.shape}")
    print(f"Label distribution: {np.bincount(y)}")
    
    # Save the feature group data temporarily
    temp_csv = f"temp_{feature_group}_data.csv"
    df.to_csv(temp_csv, index=False)
    
    # Determine model name based on feature group
    model_map = {
        'price_tech': 'tft_simple_price_tech',
        'price_fund': 'tft_simple_price_fund', 
        'price_sent': 'tft_simple_price_sent'
    }
    
    model_name = model_map[feature_group]
    
    # Create output filename
    output_file = f"outputs/33_{feature_group}_experiment.txt"
    
    # Build command arguments
    sys.argv = [
        'run_transformers.py',
        '--model', model_name,
        '--csv', temp_csv,
        '--labeler', labeler,
        '--seq_len', str(seq_len),
        '--d_model', str(d_model),
        '--n_heads', str(n_heads),
        '--n_layers', str(n_layers),
        '--dropout', str(dropout),
        '--batch_size', str(batch_size),
        '--lr', str(lr),
        '--epochs', str(epochs),
        '--patience', str(patience),
        '--label_smoothing', str(label_smoothing),
        '--ce_class_weights', ce_class_weights,
        '--out', output_file
    ]
    
    try:
        # Run the experiment
        run_main()
        
        # Read and display results
        if os.path.exists(output_file):
            with open(output_file, 'r') as f:
                content = f.read()
                print(f"\nResults saved to: {output_file}")
                
                # Extract MCC from results
                if "Mean MCC:" in content:
                    mcc_line = [line for line in content.split('\n') if "Mean MCC:" in line][0]
                    print(f"📊 {mcc_line}")
        
    except Exception as e:
        print(f"Error running experiment: {e}")
    
    finally:
        # Clean up temporary file
        if os.path.exists(temp_csv):
            os.remove(temp_csv)

def main():
    parser = argparse.ArgumentParser(description='Run feature group experiments')
    parser.add_argument('--csv', type=str, default='../Dataset_Cleaned.csv',
                       help='Path to CSV file')
    parser.add_argument('--labeler', type=str, default='weak_supervision',
                       help='Labeling method')
    parser.add_argument('--seq_len', type=int, default=45,
                       help='Sequence length')
    parser.add_argument('--d_model', type=int, default=128,
                       help='Model dimension')
    parser.add_argument('--n_heads', type=int, default=4,
                       help='Number of attention heads')
    parser.add_argument('--n_layers', type=int, default=2,
                       help='Number of layers')
    parser.add_argument('--dropout', type=float, default=0.1,
                       help='Dropout rate')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3,
                       help='Learning rate')
    parser.add_argument('--epochs', type=int, default=30,
                       help='Number of epochs')
    parser.add_argument('--patience', type=int, default=12,
                       help='Early stopping patience')
    parser.add_argument('--label_smoothing', type=float, default=0.02,
                       help='Label smoothing')
    parser.add_argument('--ce_class_weights', type=str, default='auto',
                       help='Class weights')
    
    args = parser.parse_args()
    
    # Feature groups to test
    feature_groups = ['price_tech', 'price_fund', 'price_sent']
    
    print("🚀 Starting Feature Group Experiments")
    print("="*60)
    print("Testing Simple TFT with different feature combinations:")
    print("1. Price + Technical (47 features)")
    print("2. Price + Fundamental (31 features)")
    print("3. Price + News Sentiment (20 features)")
    print("="*60)
    
    results = {}
    
    for feature_group in feature_groups:
        try:
            run_feature_group_experiment(
                feature_group=feature_group,
                csv_path=args.csv,
                labeler=args.labeler,
                seq_len=args.seq_len,
                d_model=args.d_model,
                n_heads=args.n_heads,
                n_layers=args.n_layers,
                dropout=args.dropout,
                batch_size=args.batch_size,
                lr=args.lr,
                epochs=args.epochs,
                patience=args.patience,
                label_smoothing=args.label_smoothing,
                ce_class_weights=args.ce_class_weights
            )
        except Exception as e:
            print(f"❌ Failed to run {feature_group}: {e}")
    
    print("\n" + "="*60)
    print("🎯 EXPERIMENT SUMMARY")
    print("="*60)
    print("Check the output files for detailed results:")
    print("- outputs/33_price_tech_experiment.txt")
    print("- outputs/33_price_fund_experiment.txt") 
    print("- outputs/33_price_sent_experiment.txt")
    print("\nCompare these results with your Simple TFT ensemble (MCC=0.8457)")

if __name__ == "__main__":
    main() 