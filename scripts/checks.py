#!/usr/bin/env python3
"""
Time-Series Classification Checks

Quick validation scripts for synthetic sanity checks and tiny overfit tests.

Usage:
    python scripts/checks.py --synthetic_all
    python scripts/checks.py --tiny_overfit
"""

import argparse
import subprocess
import re
import sys
from typing import Dict, Tuple


def run_synthetic_check(model: str) -> Tuple[bool, str]:
    """Run synthetic sanity check for a model."""
    print(f"Running synthetic check for {model}...")
    
    cmd = [
        'python', 'run_transformers.py',
        '--debug_synth', '1',
        '--model', model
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


def run_tiny_overfit_check() -> Tuple[bool, str]:
    """Run tiny overfit check for TST model."""
    print("Running tiny overfit check for TST...")
    
    cmd = [
        'python', 'run_transformers.py',
        '--tiny_overfit', '1',
        '--tiny_size', '256',
        '--model', 'tst'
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


def synthetic_all():
    """Run synthetic checks for all models."""
    models = ['tst', 'patchtst', 'tft', 'informer', 'autoformer']
    
    print("=" * 50)
    print("SYNTHETIC SANITY CHECKS")
    print("=" * 50)
    
    results = {}
    all_passed = True
    
    for model in models:
        success, message = run_synthetic_check(model)
        results[model] = (success, message)
        
        status = "✓ PASS" if success else "✗ FAIL"
        print(f"{model.upper():12} {status}: {message}")
        
        if not success:
            all_passed = False
    
    print("\n" + "=" * 50)
    if all_passed:
        print("✓ ALL SYNTHETIC CHECKS PASSED")
        return 0
    else:
        print("✗ SOME SYNTHETIC CHECKS FAILED")
        return 1


def tiny_overfit():
    """Run tiny overfit check for TST."""
    print("=" * 50)
    print("TINY OVERFIT CHECK")
    print("=" * 50)
    
    success, message = run_tiny_overfit_check()
    
    status = "✓ PASS" if success else "✗ FAIL"
    print(f"TST {status}: {message}")
    
    print("\n" + "=" * 50)
    if success:
        print("✓ TINY OVERFIT CHECK PASSED")
        return 0
    else:
        print("✗ TINY OVERFIT CHECK FAILED")
        return 1


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Time-Series Classification Checks')
    parser.add_argument('--synthetic_all', action='store_true',
                       help='Run synthetic sanity checks for all models')
    parser.add_argument('--tiny_overfit', action='store_true',
                       help='Run tiny overfit check for TST')
    
    args = parser.parse_args()
    
    if args.synthetic_all:
        return synthetic_all()
    elif args.tiny_overfit:
        return tiny_overfit()
    else:
        print("Please specify --synthetic_all or --tiny_overfit")
        return 1


if __name__ == '__main__':
    sys.exit(main()) 