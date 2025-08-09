#!/usr/bin/env python3
"""
Comprehensive Label Quality Analysis
Analyzes why some labeling methods work better than others for ML prediction
"""

import sys
import os
import pandas as pd
import numpy as np
from sklearn.metrics import mutual_info_score, matthews_corrcoef
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from scipy import stats
from typing import Dict, Tuple, List
import warnings
warnings.filterwarnings('ignore')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Ensure both root and label_compare module are importable regardless of CWD
if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)
label_compare_dir = os.path.join(BASE_DIR, 'label_compare')
if label_compare_dir not in sys.path:
    sys.path.append(label_compare_dir)

from data_ts import load_data
from sklearn.metrics import confusion_matrix, cohen_kappa_score

def calculate_label_quality_metrics(X: pd.DataFrame, y: pd.Series) -> Dict:
    """Calculate comprehensive label quality metrics"""
    
    # 1. BALANCE METRICS
    balance_metrics = {}
    value_counts = y.value_counts().sort_index()
    balance_metrics['class_distribution'] = value_counts.to_dict()
    balance_metrics['class_percentages'] = (value_counts / len(y) * 100).to_dict()
    balance_metrics['balance_entropy'] = stats.entropy(value_counts.values)
    balance_metrics['max_class_ratio'] = value_counts.max() / value_counts.min() if value_counts.min() > 0 else np.inf
    
    # 2. TEMPORAL CONSISTENCY
    temporal_metrics = {}
    # Label persistence (how often labels stay the same)
    label_changes = (y != y.shift(1)).sum()
    temporal_metrics['label_persistence'] = 1 - (label_changes / len(y))
    
    # Label volatility (standard deviation of label changes)
    temporal_metrics['label_volatility'] = label_changes / len(y)
    
    # Autocorrelation of labels
    if len(y) > 10:
        autocorr_1 = y.autocorr(lag=1) if hasattr(y, 'autocorr') else np.corrcoef(y[:-1], y[1:])[0,1]
        autocorr_5 = y.autocorr(lag=5) if hasattr(y, 'autocorr') else np.corrcoef(y[:-5], y[5:])[0,1]
        temporal_metrics['autocorr_lag1'] = autocorr_1 if not np.isnan(autocorr_1) else 0
        temporal_metrics['autocorr_lag5'] = autocorr_5 if not np.isnan(autocorr_5) else 0
    else:
        temporal_metrics['autocorr_lag1'] = 0
        temporal_metrics['autocorr_lag5'] = 0
    
    # 3. PREDICTABILITY METRICS
    predictability_metrics = {}
    
    # Mutual information with features (average across features)
    mi_scores = []
    for col in X.columns[:min(20, len(X.columns))]:  # Limit to first 20 features for speed
        if X[col].nunique() > 1:
            try:
                mi = mutual_info_score(X[col].fillna(X[col].median()), y)
                mi_scores.append(mi)
            except:
                continue
    
    predictability_metrics['avg_mutual_info'] = np.mean(mi_scores) if mi_scores else 0
    predictability_metrics['max_mutual_info'] = np.max(mi_scores) if mi_scores else 0
    predictability_metrics['num_informative_features'] = sum(1 for mi in mi_scores if mi > 0.01)
    
    # Simple linear model baseline performance
    try:
        X_subset = X.select_dtypes(include=[np.number]).fillna(method='ffill').fillna(0)
        if len(X_subset.columns) > 0 and len(np.unique(y)) > 1:
            X_train, X_test, y_train, y_test = train_test_split(
                X_subset.iloc[:min(1000, len(X_subset))], 
                y.iloc[:min(1000, len(y))], 
                test_size=0.3, 
                random_state=42,
                stratify=y.iloc[:min(1000, len(y))] if len(np.unique(y.iloc[:min(1000, len(y))])) > 1 else None
            )
            
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            lr = LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced')
            lr.fit(X_train_scaled, y_train)
            y_pred = lr.predict(X_test_scaled)
            
            predictability_metrics['linear_baseline_mcc'] = matthews_corrcoef(y_test, y_pred)
        else:
            predictability_metrics['linear_baseline_mcc'] = 0
    except Exception as e:
        print(f"Error in linear baseline: {e}")
        predictability_metrics['linear_baseline_mcc'] = 0
    
    # 4. NOISE METRICS
    noise_metrics = {}
    
    # Label smoothness (how much labels vary relative to feature changes)
    if len(X.columns) > 0:
        try:
            # Calculate feature changes
            feature_changes = X.select_dtypes(include=[np.number]).diff().abs().mean(axis=1).fillna(0)
            label_changes_binary = (y != y.shift(1)).astype(int).fillna(0)
            
            # Correlation between feature changes and label changes
            if feature_changes.std() > 0:
                noise_metrics['feature_label_change_corr'] = np.corrcoef(feature_changes, label_changes_binary)[0,1]
                if np.isnan(noise_metrics['feature_label_change_corr']):
                    noise_metrics['feature_label_change_corr'] = 0
            else:
                noise_metrics['feature_label_change_corr'] = 0
        except:
            noise_metrics['feature_label_change_corr'] = 0
    else:
        noise_metrics['feature_label_change_corr'] = 0
    
    # 5. STATISTICAL SIGNIFICANCE
    significance_metrics = {}
    
    # Chi-square test for independence (if applicable)
    try:
        if len(X.columns) > 0:
            # Test with first numerical feature
            first_feature = X.select_dtypes(include=[np.number]).iloc[:, 0]
            # Bin the feature into quartiles
            feature_binned = pd.qcut(first_feature.fillna(first_feature.median()), q=4, duplicates='drop')
            
            contingency_table = pd.crosstab(feature_binned, y)
            chi2, p_value = stats.chi2_contingency(contingency_table)[:2]
            significance_metrics['chi2_p_value'] = p_value
            significance_metrics['chi2_statistic'] = chi2
        else:
            significance_metrics['chi2_p_value'] = 1.0
            significance_metrics['chi2_statistic'] = 0
    except:
        significance_metrics['chi2_p_value'] = 1.0
        significance_metrics['chi2_statistic'] = 0
    
    return {
        'balance': balance_metrics,
        'temporal': temporal_metrics,
        'predictability': predictability_metrics,
        'noise': noise_metrics,
        'significance': significance_metrics
    }

def analyze_all_labeling_methods():
    """Analyze all labeling methods for quality"""
    
    # Get LSTM results for reference
    lstm_results = {
        'ema_slope': 0.4842,
        'ema_slope_hysteresis': 0.4699,
        'multi_res_ema': 0.5223,
        'ordinal_two_thresholds': 0.4842,
        'regime_ema_slope': 0.4699,
        'weak_supervision': 0.5768,
        'kalman_trend': 0.5275,
        'triple_barrier': 0.0000,
        'rolling_slope': 0.2611,
        'attention_historical_patterns': 0.0000,
        'price_momentum_classifier': 0.0000,
        'price_gap_continuation': 0.0000,
        'daily_range_breakout': 0.0000,
        'price_acceleration_detector': 0.0000,
        'intraday_range_classifier': 0.0000
    }
    
    methods_to_analyze = [
        'multi_res_ema',  # Best performer
        'weak_supervision',  # Good performer
        'kalman_trend',  # Good performer
        'attention_historical_patterns',  # Failed completely
        'triple_barrier',  # Failed completely
        'rolling_slope',  # Poor performer
        'price_acceleration_detector',  # Failed completely
    ]
    
    results = {}
    
    print("🔍 COMPREHENSIVE LABEL QUALITY ANALYSIS")
    print("=" * 60)
    
    for method in methods_to_analyze:
        print(f"\n📊 Analyzing: {method}")
        print("-" * 40)
        
        try:
            # Load data (try current dir, then parent)
            candidates = [
                os.path.join(BASE_DIR, 'Dataset_Cleaned.csv'),
                os.path.join(BASE_DIR, '..', 'Dataset_Cleaned.csv'),
                'Dataset_Cleaned.csv',
                os.path.join('..', 'Dataset_Cleaned.csv')
            ]
            csv_path = next((p for p in candidates if os.path.exists(p)), candidates[0])
            X, y = load_data(csv_path, method)
            
            # Calculate quality metrics
            quality_metrics = calculate_label_quality_metrics(X, y)
            
            # Get LSTM performance for reference
            lstm_mcc = lstm_results.get(method, 0.0)
            
            results[method] = {
                'lstm_mcc': lstm_mcc,
                'quality_metrics': quality_metrics
            }
            
            # Print key findings
            balance = quality_metrics['balance']
            temporal = quality_metrics['temporal']
            predict = quality_metrics['predictability']
            
            print(f"LSTM MCC: {lstm_mcc:.4f}")
            print(f"Class Distribution: {balance['class_percentages']}")
            print(f"Balance Entropy: {balance['balance_entropy']:.3f}")
            print(f"Max/Min Class Ratio: {balance['max_class_ratio']:.2f}")
            print(f"Label Persistence: {temporal['label_persistence']:.3f}")
            print(f"Autocorr Lag1: {temporal['autocorr_lag1']:.3f}")
            print(f"Avg Mutual Info: {predict['avg_mutual_info']:.4f}")
            print(f"Linear Baseline MCC: {predict['linear_baseline_mcc']:.4f}")
            
        except Exception as e:
            print(f"❌ Error analyzing {method}: {e}")
            results[method] = {'error': str(e)}
    
    return results

def print_quality_ranking(results: Dict):
    """Print methods ranked by quality indicators"""
    
    print("\n🏆 LABEL QUALITY RANKING")
    print("=" * 60)
    
    # Collect metrics for ranking
    method_scores = []
    
    for method, data in results.items():
        if 'error' in data:
            continue
            
        metrics = data['quality_metrics']
        lstm_mcc = data['lstm_mcc']
        
        # Calculate composite quality score
        balance_score = metrics['balance']['balance_entropy']  # Higher is better
        predictability_score = metrics['predictability']['linear_baseline_mcc']  # Higher is better
        temporal_score = 1 - abs(metrics['temporal']['autocorr_lag1'])  # Closer to 0 is better
        mutual_info_score = metrics['predictability']['avg_mutual_info']  # Higher is better
        
        composite_score = (
            balance_score * 0.25 + 
            predictability_score * 0.4 + 
            temporal_score * 0.2 + 
            mutual_info_score * 0.15
        )
        
        method_scores.append({
            'method': method,
            'lstm_mcc': lstm_mcc,
            'composite_score': composite_score,
            'balance_entropy': balance_score,
            'linear_baseline_mcc': predictability_score,
            'mutual_info': mutual_info_score,
            'temporal_quality': temporal_score
        })
    
    # Sort by composite score
    method_scores.sort(key=lambda x: x['composite_score'], reverse=True)
    
    print(f"{'Method':<25} {'LSTM MCC':<10} {'Composite':<10} {'Balance':<8} {'Predict':<8} {'MutualInfo':<10}")
    print("-" * 80)
    
    for score_data in method_scores:
        print(f"{score_data['method']:<25} "
              f"{score_data['lstm_mcc']:<10.4f} "
              f"{score_data['composite_score']:<10.4f} "
              f"{score_data['balance_entropy']:<8.3f} "
              f"{score_data['linear_baseline_mcc']:<8.4f} "
              f"{score_data['mutual_info']:<10.4f}")
    
    return method_scores

def identify_problematic_patterns(results: Dict):
    """Identify why some methods fail completely"""
    
    print("\n🚨 FAILURE ANALYSIS")
    print("=" * 60)
    
    failed_methods = []
    good_methods = []
    
    for method, data in results.items():
        if 'error' in data:
            continue
            
        lstm_mcc = data['lstm_mcc']
        if lstm_mcc <= 0.01:  # Essentially failed
            failed_methods.append((method, data))
        else:
            good_methods.append((method, data))
    
    print("❌ FAILED METHODS:")
    for method, data in failed_methods:
        metrics = data['quality_metrics']
        balance = metrics['balance']
        predict = metrics['predictability']
        
        print(f"\n{method}:")
        print(f"  - Max/Min Class Ratio: {balance['max_class_ratio']:.2f}")
        print(f"  - Linear Baseline MCC: {predict['linear_baseline_mcc']:.4f}")
        print(f"  - Avg Mutual Info: {predict['avg_mutual_info']:.4f}")
        print(f"  - Chi2 p-value: {metrics['significance']['chi2_p_value']:.4f}")
    
    print("\n✅ SUCCESSFUL METHODS:")
    for method, data in good_methods:
        metrics = data['quality_metrics']
        balance = metrics['balance']
        predict = metrics['predictability']
        
        print(f"\n{method} (LSTM MCC: {data['lstm_mcc']:.4f}):")
        print(f"  - Max/Min Class Ratio: {balance['max_class_ratio']:.2f}")
        print(f"  - Linear Baseline MCC: {predict['linear_baseline_mcc']:.4f}")
        print(f"  - Avg Mutual Info: {predict['avg_mutual_info']:.4f}")
        print(f"  - Chi2 p-value: {metrics['significance']['chi2_p_value']:.4f}")

def compare_labels_pairs(csv_path: str, a: str, b: str):
    """Compare two label columns from dataset_with_all_labels.csv.
    Prints confusion matrix, agreement, Cohen's kappa, and MCC between labels.
    """
    df = pd.read_csv(csv_path)
    col_a = f'label_{a}'
    col_b = f'label_{b}'
    if col_a not in df.columns or col_b not in df.columns:
        print(f"Columns not found: {col_a} or {col_b}")
        return
    y_a = df[col_a].astype(int)
    y_b = df[col_b].astype(int)
    cm = confusion_matrix(y_a, y_b, labels=[0,1,2])
    total = len(y_a)
    agree = (y_a == y_b).sum()
    agreement = agree / total
    kappa = cohen_kappa_score(y_a, y_b, labels=[0,1,2])
    mcc = matthews_corrcoef(y_a, y_b)
    print(f"\n🔗 LABEL COMPARISON: {a} vs {b}")
    print("Confusion (rows=a, cols=b; order 0,1,2):")
    print(cm)
    print(f"Agreement: {agreement:.4f}")
    print(f"Cohen's kappa: {kappa:.4f}")
    print(f"MCC: {mcc:.4f}")

if __name__ == "__main__":
    # Run comprehensive analysis
    results = analyze_all_labeling_methods()
    
    # Print rankings
    method_scores = print_quality_ranking(results)
    
    # Identify problematic patterns
    identify_problematic_patterns(results)
    
    print("\n💡 KEY INSIGHTS:")
    print("=" * 60)
    print("1. Balance alone doesn't guarantee success")
    print("2. Predictability (linear baseline MCC) is crucial")
    print("3. Mutual information with features indicates label quality")
    print("4. Failed methods likely have fundamental unpredictability")
    print("5. Temporal consistency matters for time series")

    # Pairwise comparison: weak_supervision vs attention_historical_patterns
    try:
        candidates = [
            os.path.join(BASE_DIR, 'dataset_with_all_labels.csv'),
            os.path.join(BASE_DIR, '..', 'dataset_with_all_labels.csv'),
            'dataset_with_all_labels.csv',
            os.path.join('..', 'dataset_with_all_labels.csv')
        ]
        labels_csv = next((p for p in candidates if os.path.exists(p)), candidates[0])
        compare_labels_pairs(labels_csv, 'weak_supervision', 'attention_historical_patterns')
    except Exception as e:
        print(f"Pairwise comparison error: {e}")