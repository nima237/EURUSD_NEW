#!/usr/bin/env python3
"""
Time-Series Classification Benchmark Suite

Runs a comprehensive set of robust recipes for transformer models with anti-collapse
mechanisms, detailed diagnostics, and aggregated reporting.

Example CLI:
    python scripts/run_suite.py \
      --csv ../Dataset_Cleaned.csv --labeler weak_supervision \
      --out_dir outputs/ --seed 42 --n_splits 2 --embargo 2 --run_synth 1 --run_tiny 1

Expected outputs:
    - Detailed logs per model: outputs/{model}_suite.txt
    - Aggregated CSV: outputs/suite_summary.csv
    - Report: outputs/suite_summary.md
"""

import argparse
import subprocess
import sys
import os
import re
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import time
import json


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Time-Series Classification Benchmark Suite')
    
    # Data arguments
    parser.add_argument('--csv', type=str, required=True,
                       help='Path to CSV file')
    parser.add_argument('--labeler', type=str, default='weak_supervision',
                       help='Labeling method')
    
    # Output arguments
    parser.add_argument('--out_dir', type=str, default='outputs/',
                       help='Output directory')
    
    # Training arguments
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--n_splits', type=int, default=2,
                       help='Number of CV splits')
    parser.add_argument('--embargo', type=int, default=2,
                       help='Embargo period')
    parser.add_argument('--device', type=str, default='auto',
                       help='Device (auto/cpu/cuda)')
    
    # Suite options
    parser.add_argument('--run_synth', type=int, default=1,
                       help='Run synthetic sanity checks (1/0)')
    parser.add_argument('--run_tiny', type=int, default=1,
                       help='Run tiny overfit checks (1/0)')
    
    return parser.parse_args()


def get_recipe_configs(n_splits: int, embargo: int) -> Dict[str, List[str]]:
    """Get robust recipe configurations for all models."""
    
    recipes = {
        'tst': [
            '--model', 'tst', '--loss', 'ce', '--seq_len', '96',
            '--d_model', '128', '--n_heads', '4', '--n_layers', '4', '--dropout', '0.10',
            '--batch_size', '32', '--epochs', '80', '--lr', '8e-4', '--weight_decay', '1e-3',
            '--balanced_sampler', '1', '--ce_class_weights', 'auto', '--label_smoothing', '0.10',
            '--lambda_entropy', '0.02', '--lambda_var', '0.01',
            '--anti_collapse', '1', '--anti_collapse_patience', '2', '--anti_collapse_boost', '3.0',
            '--reinit_head_on_collapse', '1', '--ema_pause_on_collapse', '1',
            '--init_head_with_priors', '1', '--head_start_epochs', '4',
            '--clip_grad_norm', '1.0', '--use_ema', '0', '--cosine', '1', '--warmup_frac', '0.10',
            '--n_splits', str(n_splits), '--embargo', str(embargo)
        ],
        
        'patchtst': [
            '--model', 'patchtst', '--loss', 'ce', '--seq_len', '60',
            '--d_model', '128', '--n_heads', '4', '--n_layers', '3', '--dropout', '0.10',
            '--batch_size', '32', '--epochs', '60', '--lr', '8e-4', '--weight_decay', '1e-3',
            '--balanced_sampler', '0', '--ce_class_weights', 'auto', '--label_smoothing', '0.10',
            '--lambda_entropy', '0.05', '--lambda_var', '0.01',
            '--anti_collapse', '1', '--anti_collapse_patience', '3', '--anti_collapse_boost', '2.0',
            '--reinit_head_on_collapse', '1', '--ema_pause_on_collapse', '1',
            '--init_head_with_priors', '1', '--head_start_epochs', '4',
            '--clip_grad_norm', '1.0', '--use_ema', '0', '--cosine', '1', '--warmup_frac', '0.10',
            '--n_splits', str(n_splits), '--embargo', str(embargo)
        ],
        
        'tft': [
            '--model', 'tft', '--loss', 'ce', '--seq_len', '96',
            '--d_model', '128', '--n_heads', '4', '--n_layers', '3', '--dropout', '0.10',
            '--batch_size', '32', '--epochs', '60', '--lr', '6e-4', '--weight_decay', '1e-3',
            '--balanced_sampler', '1', '--ce_class_weights', 'auto', '--label_smoothing', '0.10',
            '--lambda_entropy', '0.02', '--lambda_var', '0.01',
            '--anti_collapse', '1', '--anti_collapse_patience', '2', '--anti_collapse_boost', '3.0',
            '--reinit_head_on_collapse', '1', '--ema_pause_on_collapse', '1',
            '--init_head_with_priors', '1', '--head_start_epochs', '5',
            '--clip_grad_norm', '1.0', '--use_ema', '0', '--cosine', '1', '--warmup_frac', '0.10',
            '--n_splits', str(n_splits), '--embargo', str(embargo)
        ],
        
        'informer': [
            '--model', 'informer', '--loss', 'ce', '--seq_len', '96',
            '--d_model', '128', '--n_heads', '4', '--n_layers', '3', '--dropout', '0.15',
            '--batch_size', '32', '--epochs', '60', '--lr', '6e-4', '--weight_decay', '1e-4',
            '--balanced_sampler', '1', '--ce_class_weights', 'auto', '--label_smoothing', '0.10',
            '--lambda_entropy', '0.02', '--lambda_var', '0.01',
            '--anti_collapse', '1', '--anti_collapse_patience', '2', '--anti_collapse_boost', '3.0',
            '--reinit_head_on_collapse', '1', '--ema_pause_on_collapse', '1',
            '--init_head_with_priors', '1', '--head_start_epochs', '5',
            '--clip_grad_norm', '1.0', '--use_ema', '0', '--cosine', '1', '--warmup_frac', '0.10',
            '--n_splits', str(n_splits), '--embargo', str(embargo)
        ],
        
        'autoformer': [
            '--model', 'autoformer', '--loss', 'ce', '--seq_len', '96',
            '--d_model', '128', '--n_heads', '4', '--n_layers', '3', '--dropout', '0.15',
            '--batch_size', '32', '--epochs', '60', '--lr', '6e-4', '--weight_decay', '1e-4',
            '--balanced_sampler', '1', '--ce_class_weights', 'auto', '--label_smoothing', '0.10',
            '--lambda_entropy', '0.02', '--lambda_var', '0.01',
            '--anti_collapse', '1', '--anti_collapse_patience', '2', '--anti_collapse_boost', '3.0',
            '--reinit_head_on_collapse', '1', '--ema_pause_on_collapse', '1',
            '--init_head_with_priors', '1', '--head_start_epochs', '5',
            '--clip_grad_norm', '1.0', '--use_ema', '0', '--cosine', '1', '--warmup_frac', '0.10',
            '--n_splits', str(n_splits), '--embargo', str(embargo)
        ]
    }
    
    return recipes


def run_synthetic_check(model: str, out_dir: str) -> Tuple[bool, str]:
    """Run synthetic sanity check for a model."""
    print(f"Running synthetic check for {model}...")
    
    cmd = [
        'python', 'run_transformers.py',
        '--debug_synth', '1',
        '--model', model,
        '--out', f'{out_dir}/{model}_synthetic.txt'
    ]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        
        if result.returncode != 0:
            return False, f"Command failed: {result.stderr}"
        
        # Parse output for unique predictions
        output = result.stdout
        unique_preds_match = re.search(r'unique_preds=\[([^\]]+)\]', output)
        
        if unique_preds_match:
            unique_preds = unique_preds_match.group(1).split(', ')
            unique_preds = [int(p) for p in unique_preds if p.isdigit()]
            
            if len(unique_preds) >= 2:
                return True, f"PASS: {len(unique_preds)} unique classes predicted"
            else:
                return False, f"FAIL: Only {len(unique_preds)} unique class predicted"
        else:
            return False, "FAIL: Could not parse unique predictions"
            
    except subprocess.TimeoutExpired:
        return False, "FAIL: Timeout"
    except Exception as e:
        return False, f"FAIL: {str(e)}"


def run_tiny_overfit_check(model: str, out_dir: str) -> Tuple[bool, str]:
    """Run tiny overfit check for a model."""
    print(f"Running tiny overfit check for {model}...")
    
    cmd = [
        'python', 'run_transformers.py',
        '--tiny_overfit', '1',
        '--tiny_size', '256',
        '--model', model,
        '--out', f'{out_dir}/{model}_tiny.txt'
    ]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        
        if result.returncode != 0:
            return False, f"Command failed: {result.stderr}"
        
        # Parse output for training accuracy
        output = result.stdout
        train_acc_match = re.search(r'train_acc=([\d.]+)', output)
        
        if train_acc_match:
            train_acc = float(train_acc_match.group(1))
            if train_acc >= 0.95:
                return True, f"PASS: Training accuracy {train_acc:.3f} >= 0.95"
            else:
                return False, f"FAIL: Training accuracy {train_acc:.3f} < 0.95"
        else:
            return False, "FAIL: Could not parse training accuracy"
            
    except subprocess.TimeoutExpired:
        return False, "FAIL: Timeout"
    except Exception as e:
        return False, f"FAIL: {str(e)}"


def parse_model_output(output: str) -> Dict:
    """Parse model output to extract metrics."""
    metrics = {}
    
    # Parse aggregated results
    mcc_match = re.search(r'Mean MCC: ([\d.-]+) ± ([\d.-]+)', output)
    if mcc_match:
        metrics['mcc_mean'] = float(mcc_match.group(1))
        metrics['mcc_std'] = float(mcc_match.group(2))
    
    f1_macro_match = re.search(r'Mean F1 Macro: ([\d.-]+) ± ([\d.-]+)', output)
    if f1_macro_match:
        metrics['f1_macro_mean'] = float(f1_macro_match.group(1))
        metrics['f1_macro_std'] = float(f1_macro_match.group(2))
    
    f1_weighted_match = re.search(r'Mean F1 Weighted: ([\d.-]+) ± ([\d.-]+)', output)
    if f1_weighted_match:
        metrics['f1_weighted_mean'] = float(f1_weighted_match.group(1))
        metrics['f1_weighted_std'] = float(f1_weighted_match.group(2))
    
    ba_match = re.search(r'Mean Balanced Accuracy: ([\d.-]+) ± ([\d.-]+)', output)
    if ba_match:
        metrics['ba_mean'] = float(ba_match.group(1))
        metrics['ba_std'] = float(ba_match.group(2))
    
    temp_match = re.search(r'Mean Temperature: ([\d.-]+) ± ([\d.-]+)', output)
    if temp_match:
        metrics['temp_mean'] = float(temp_match.group(1))
        metrics['temp_std'] = float(temp_match.group(2))
    
    # Parse per-fold results
    fold_results = []
    fold_pattern = r'Fold (\d+): MCC=([\d.-]+), F1_macro=([\d.-]+), F1_weighted=([\d.-]+), BA=([\d.-]+), T=([\d.-]+)'
    
    for match in re.finditer(fold_pattern, output):
        fold_results.append({
            'fold': int(match.group(1)),
            'mcc': float(match.group(2)),
            'f1_macro': float(match.group(3)),
            'f1_weighted': float(match.group(4)),
            'ba': float(match.group(5)),
            'temp': float(match.group(6))
        })
    
    metrics['fold_results'] = fold_results
    
    # Parse collapse detection
    collapse_detected = 'WARNING: Collapse detected' in output
    metrics['collapse_detected'] = collapse_detected
    
    # Parse unique predictions
    unique_preds_match = re.search(r'unique_preds=(\d+)', output)
    if unique_preds_match:
        metrics['unique_preds'] = int(unique_preds_match.group(1))
    else:
        metrics['unique_preds'] = 3  # Default assumption
    
    return metrics


def run_model_recipe(model: str, recipe_args: List[str], csv_path: str, labeler: str, out_dir: str) -> Dict:
    """Run a single model recipe and parse results."""
    print(f"Running {model} recipe...")
    
    cmd = [
        'python', 'run_transformers.py',
        '--csv', csv_path,
        '--labeler', labeler,
        '--out', f'{out_dir}/{model}_suite.txt'
    ] + recipe_args
    
    start_time = time.time()
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
        training_time = time.time() - start_time
        
        if result.returncode != 0:
            print(f"ERROR: {model} failed with return code {result.returncode}")
            print(f"STDERR: {result.stderr}")
            return {
                'model': model,
                'success': False,
                'error': result.stderr,
                'training_time': training_time
            }
        
        # Parse the output
        metrics = parse_model_output(result.stdout)
        metrics['model'] = model
        metrics['success'] = True
        metrics['training_time'] = training_time
        
        print(f"✓ {model} completed in {training_time:.1f}s")
        print(f"  MCC: {metrics.get('mcc_mean', 'N/A'):.4f} ± {metrics.get('mcc_std', 'N/A'):.4f}")
        print(f"  F1 Macro: {metrics.get('f1_macro_mean', 'N/A'):.4f} ± {metrics.get('f1_macro_std', 'N/A'):.4f}")
        
        return metrics
        
    except subprocess.TimeoutExpired:
        print(f"ERROR: {model} timed out after 1 hour")
        return {
            'model': model,
            'success': False,
            'error': 'Timeout',
            'training_time': 3600
        }
    except Exception as e:
        print(f"ERROR: {model} failed with exception: {str(e)}")
        return {
            'model': model,
            'success': False,
            'error': str(e),
            'training_time': time.time() - start_time
        }


def create_summary_csv(results: List[Dict], out_dir: str) -> str:
    """Create summary CSV from results."""
    csv_path = f'{out_dir}/suite_summary.csv'
    
    rows = []
    for result in results:
        if not result['success']:
            continue
            
        for fold_result in result.get('fold_results', []):
            row = {
                'model': result['model'],
                'fold': fold_result['fold'],
                'mcc': fold_result['mcc'],
                'f1_macro': fold_result['f1_macro'],
                'f1_weighted': fold_result['f1_weighted'],
                'ba': fold_result['ba'],
                'temp': fold_result['temp'],
                'unique_preds': result.get('unique_preds', 3),
                'collapse_detected': result.get('collapse_detected', False),
                'training_time_sec': result['training_time']
            }
            rows.append(row)
    
    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)
    print(f"Summary CSV saved to {csv_path}")
    
    return csv_path


def create_summary_markdown(results: List[Dict], out_dir: str) -> str:
    """Create summary markdown report."""
    md_path = f'{out_dir}/suite_summary.md'
    
    # Filter successful results
    successful_results = [r for r in results if r['success']]
    
    if not successful_results:
        with open(md_path, 'w') as f:
            f.write("# Time-Series Classification Benchmark Results\n\n")
            f.write("❌ No models completed successfully.\n")
        return md_path
    
    # Create summary table
    table_rows = []
    for result in successful_results:
        model = result['model']
        mcc_mean = result.get('mcc_mean', 0)
        mcc_std = result.get('mcc_std', 0)
        f1_macro_mean = result.get('f1_macro_mean', 0)
        f1_macro_std = result.get('f1_macro_std', 0)
        ba_mean = result.get('ba_mean', 0)
        ba_std = result.get('ba_std', 0)
        temp_mean = result.get('temp_mean', 1.0)
        temp_std = result.get('temp_std', 0)
        collapse = result.get('collapse_detected', False)
        
        table_rows.append({
            'Model': model.upper(),
            'MCC': f"{mcc_mean:.4f} ± {mcc_std:.4f}",
            'F1 Macro': f"{f1_macro_mean:.4f} ± {f1_macro_std:.4f}",
            'Balanced Acc': f"{ba_mean:.4f} ± {ba_std:.4f}",
            'Temperature': f"{temp_mean:.3f} ± {temp_std:.3f}",
            'Collapse': '⚠️' if collapse else '✓'
        })
    
    # Sort by MCC descending
    table_rows.sort(key=lambda x: float(x['MCC'].split(' ± ')[0]), reverse=True)
    
    # Write markdown
    with open(md_path, 'w') as f:
        f.write("# Time-Series Classification Benchmark Results\n\n")
        
        # Summary statistics
        f.write("## Summary\n\n")
        if table_rows:
            best_model = table_rows[0]['Model']
            best_mcc = float(table_rows[0]['MCC'].split(' ± ')[0])
            if len(table_rows) > 1:
                second_mcc = float(table_rows[1]['MCC'].split(' ± ')[0])
                gap = best_mcc - second_mcc
                f.write(f"- **Best Model**: {best_model} (MCC: {best_mcc:.4f})\n")
                f.write(f"- **Gap to Second**: {gap:.4f}\n")
            else:
                f.write(f"- **Best Model**: {best_model} (MCC: {best_mcc:.4f})\n")
        
        f.write("\n## Results Table\n\n")
        f.write("| Model | MCC | F1 Macro | Balanced Acc | Temperature | Collapse |\n")
        f.write("|-------|-----|----------|--------------|-------------|----------|\n")
        
        for row in table_rows:
            f.write(f"| {row['Model']} | {row['MCC']} | {row['F1 Macro']} | {row['Balanced Acc']} | {row['Temperature']} | {row['Collapse']} |\n")
        
        f.write("\n## Model Details\n\n")
        for result in successful_results:
            f.write(f"### {result['model'].upper()}\n")
            f.write(f"- Training Time: {result['training_time']:.1f}s\n")
            f.write(f"- Unique Predictions: {result.get('unique_preds', 3)}\n")
            f.write(f"- Collapse Detected: {'Yes' if result.get('collapse_detected', False) else 'No'}\n\n")
    
    print(f"Summary markdown saved to {md_path}")
    return md_path


def main():
    """Main benchmark suite runner."""
    args = parse_args()
    
    # Create output directory
    os.makedirs(args.out_dir, exist_ok=True)
    
    # Set random seed
    np.random.seed(args.seed)
    
    print("=" * 60)
    print("TIME-SERIES CLASSIFICATION BENCHMARK SUITE")
    print("=" * 60)
    print(f"CSV: {args.csv}")
    print(f"Labeler: {args.labeler}")
    print(f"Output Directory: {args.out_dir}")
    print(f"CV Splits: {args.n_splits}, Embargo: {args.embargo}")
    print(f"Seed: {args.seed}")
    print()
    
    # Get recipe configurations
    recipes = get_recipe_configs(args.n_splits, args.embargo)
    
    # Run synthetic checks if requested
    if args.run_synth:
        print("Running synthetic sanity checks...")
        synth_results = {}
        for model in recipes.keys():
            success, message = run_synthetic_check(model, args.out_dir)
            synth_results[model] = (success, message)
            print(f"  {model}: {message}")
        print()
    
    # Run tiny overfit checks if requested
    if args.run_tiny:
        print("Running tiny overfit checks...")
        tiny_results = {}
        for model in ['tst']:  # Only test TST for tiny overfit
            success, message = run_tiny_overfit_check(model, args.out_dir)
            tiny_results[model] = (success, message)
            print(f"  {model}: {message}")
        print()
    
    # Run main recipes
    print("Running main benchmark recipes...")
    results = []
    
    for model, recipe_args in recipes.items():
        result = run_model_recipe(model, recipe_args, args.csv, args.labeler, args.out_dir)
        results.append(result)
        print()
    
    # Create summary reports
    print("Creating summary reports...")
    csv_path = create_summary_csv(results, args.out_dir)
    md_path = create_summary_markdown(results, args.out_dir)
    
    # Print final summary
    print("\n" + "=" * 60)
    print("BENCHMARK SUITE COMPLETED")
    print("=" * 60)
    
    successful_models = [r for r in results if r['success']]
    if successful_models:
        best_result = max(successful_models, key=lambda x: x.get('mcc_mean', 0))
        print(f"Best Model: {best_result['model'].upper()}")
        print(f"Best MCC: {best_result.get('mcc_mean', 0):.4f} ± {best_result.get('mcc_std', 0):.4f}")
    else:
        print("❌ No models completed successfully")
    
    print(f"\nResults saved to:")
    print(f"  CSV: {csv_path}")
    print(f"  Markdown: {md_path}")


if __name__ == '__main__':
    main() 