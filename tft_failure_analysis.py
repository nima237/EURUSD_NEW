#!/usr/bin/env python3
"""
TFT-Specific Failure Analysis
Analyzes why TFT fails on certain labeling methods while LSTM sometimes succeeds
"""

import sys
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')

sys.path.append('label_compare')
from data_ts import load_data

def analyze_sequence_level_patterns(X: pd.DataFrame, y: pd.Series, seq_len: int = 96) -> Dict:
    """Analyze patterns at the sequence level (what TFT sees)"""
    
    results = {}
    
    # Create sequences like TFT does
    sequences_X = []
    sequences_y = []
    
    for i in range(seq_len, len(X)):
        seq_X = X.iloc[i-seq_len:i].values
        seq_y = y.iloc[i]
        sequences_X.append(seq_X)
        sequences_y.append(seq_y)
    
    sequences_X = np.array(sequences_X)
    sequences_y = np.array(sequences_y)
    
    print(f"Created {len(sequences_X)} sequences of length {seq_len}")
    
    # 1. Sequence-level label consistency
    # Check if similar sequences have similar labels
    from sklearn.metrics.pairwise import cosine_similarity
    
    # Sample subset for computational efficiency
    n_sample = min(500, len(sequences_X))
    indices = np.random.choice(len(sequences_X), n_sample, replace=False)
    
    sample_X = sequences_X[indices]
    sample_y = sequences_y[indices]
    
    # Flatten sequences for similarity computation
    flattened_X = sample_X.reshape(n_sample, -1)
    
    # Compute pairwise similarities
    similarities = cosine_similarity(flattened_X)
    
    # For each sequence, find most similar sequences and check label consistency
    consistency_scores = []
    
    for i in range(n_sample):
        # Get top 10 most similar sequences (excluding self)
        sim_scores = similarities[i]
        top_indices = np.argsort(sim_scores)[-11:-1]  # Exclude self, get top 10
        
        # Check how often they have the same label
        same_label_count = np.sum(sample_y[top_indices] == sample_y[i])
        consistency_score = same_label_count / 10
        consistency_scores.append(consistency_score)
    
    results['sequence_consistency'] = np.mean(consistency_scores)
    
    # 2. Feature importance stability across sequences
    # Check if important features are consistent across sequences with same label
    feature_importance_stability = []
    
    for class_label in np.unique(sample_y):
        class_indices = np.where(sample_y == class_label)[0]
        if len(class_indices) < 5:
            continue
            
        # For sequences with same label, check feature variance
        class_sequences = flattened_X[class_indices]
        feature_variances = np.var(class_sequences, axis=0)
        
        # Stability = 1 - normalized variance (lower variance = higher stability)
        stability = 1 - (feature_variances / (np.max(feature_variances) + 1e-8))
        feature_importance_stability.append(np.mean(stability))
    
    results['feature_stability'] = np.mean(feature_importance_stability) if feature_importance_stability else 0
    
    # 3. Temporal attention patterns
    # Check if there are consistent temporal patterns for each class
    temporal_patterns = {}
    
    for class_label in np.unique(sample_y):
        class_indices = np.where(sample_y == class_label)[0]
        if len(class_indices) < 5:
            continue
            
        class_sequences = sample_X[class_indices]  # Keep original shape
        
        # Calculate mean sequence for this class
        mean_sequence = np.mean(class_sequences, axis=0)
        
        # Calculate how much each time step varies from the mean
        temporal_variance = np.var(class_sequences, axis=0)
        
        # Average across features to get per-timestep variance
        timestep_variance = np.mean(temporal_variance, axis=1)
        
        # Stability = 1 - normalized variance
        temporal_stability = 1 - (timestep_variance / (np.max(timestep_variance) + 1e-8))
        
        temporal_patterns[class_label] = {
            'stability': np.mean(temporal_stability),
            'early_importance': np.mean(temporal_stability[:seq_len//3]),  # First third
            'late_importance': np.mean(temporal_stability[-seq_len//3:])   # Last third
        }
    
    results['temporal_patterns'] = temporal_patterns
    
    # 4. Sequence diversity within classes
    # High diversity = harder for attention to learn consistent patterns
    diversity_scores = []
    
    for class_label in np.unique(sample_y):
        class_indices = np.where(sample_y == class_label)[0]
        if len(class_indices) < 5:
            continue
            
        class_sequences = flattened_X[class_indices]
        
        # Calculate pairwise distances within class
        from sklearn.metrics.pairwise import euclidean_distances
        distances = euclidean_distances(class_sequences)
        
        # Average distance (higher = more diverse = harder to learn)
        avg_distance = np.mean(distances[np.triu_indices_from(distances, k=1)])
        diversity_scores.append(avg_distance)
    
    results['intra_class_diversity'] = np.mean(diversity_scores) if diversity_scores else 0
    
    return results

def compare_methods_for_tft_suitability():
    """Compare methods specifically for TFT suitability"""
    
    methods = [
        ('multi_res_ema', 0.3570),      # TFT success
        ('weak_supervision', 0.3078),   # TFT moderate success  
        ('attention_historical_patterns', 0.0000),  # TFT complete failure
        ('triple_barrier', 0.0000),     # TFT complete failure
        ('price_acceleration_detector', 0.0000),    # TFT complete failure
    ]
    
    print("🤖 TFT-SPECIFIC SUITABILITY ANALYSIS")
    print("=" * 60)
    
    results = {}
    
    for method_name, tft_mcc in methods:
        print(f"\n📊 Analyzing: {method_name} (TFT MCC: {tft_mcc:.4f})")
        print("-" * 50)
        
        try:
            # Load data
            X, y = load_data('Dataset_Cleaned.csv', method_name)
            
            # Analyze sequence-level patterns
            seq_analysis = analyze_sequence_level_patterns(X, y)
            
            results[method_name] = {
                'tft_mcc': tft_mcc,
                'sequence_analysis': seq_analysis
            }
            
            # Print key findings
            print(f"Sequence Consistency: {seq_analysis['sequence_consistency']:.4f}")
            print(f"Feature Stability: {seq_analysis['feature_stability']:.4f}")
            print(f"Intra-class Diversity: {seq_analysis['intra_class_diversity']:.2f}")
            
            print("Temporal Patterns by Class:")
            for class_label, patterns in seq_analysis['temporal_patterns'].items():
                print(f"  Class {class_label}: Stability={patterns['stability']:.3f}, "
                      f"Early={patterns['early_importance']:.3f}, Late={patterns['late_importance']:.3f}")
            
        except Exception as e:
            print(f"❌ Error analyzing {method_name}: {e}")
            results[method_name] = {'error': str(e)}
    
    return results

def provide_tft_optimization_recommendations(results: Dict):
    """Provide specific recommendations for improving TFT performance"""
    
    print("\n🎯 TFT OPTIMIZATION RECOMMENDATIONS")
    print("=" * 60)
    
    # Analyze successful vs failed methods
    successful_methods = []
    failed_methods = []
    
    for method, data in results.items():
        if 'error' in data:
            continue
            
        if data['tft_mcc'] > 0.2:
            successful_methods.append((method, data))
        else:
            failed_methods.append((method, data))
    
    if successful_methods:
        print("\n✅ SUCCESSFUL METHODS CHARACTERISTICS:")
        for method, data in successful_methods:
            seq_analysis = data['sequence_analysis']
            print(f"\n{method}:")
            print(f"  - High sequence consistency: {seq_analysis['sequence_consistency']:.4f}")
            print(f"  - Good feature stability: {seq_analysis['feature_stability']:.4f}")
            print(f"  - Manageable diversity: {seq_analysis['intra_class_diversity']:.2f}")
    
    if failed_methods:
        print("\n❌ FAILED METHODS CHARACTERISTICS:")
        for method, data in failed_methods:
            seq_analysis = data['sequence_analysis']
            print(f"\n{method}:")
            print(f"  - Poor sequence consistency: {seq_analysis['sequence_consistency']:.4f}")
            print(f"  - Low feature stability: {seq_analysis['feature_stability']:.4f}")
            print(f"  - High diversity: {seq_analysis['intra_class_diversity']:.2f}")
    
    print("\n💡 SPECIFIC TFT IMPROVEMENTS:")
    print("1. **Sequence Length Optimization**: Try shorter sequences (30-45) for unstable labels")
    print("2. **Attention Regularization**: Add attention entropy loss to prevent collapse")
    print("3. **Feature Selection Penalty**: Penalize inconsistent feature selection")
    print("4. **Temporal Weighting**: Give more weight to recent timesteps for unstable patterns")
    print("5. **Class-Specific Architecture**: Different attention heads for different classes")
    print("6. **Ensemble Approach**: Combine TFT with simpler models for unstable labels")
    
    print("\n🚨 CRITICAL INSIGHT:")
    print("Methods with sequence_consistency < 0.4 are fundamentally unsuitable for TFT!")
    print("Consider using simpler models (LSTM, Linear) for these labels.")

if __name__ == "__main__":
    np.random.seed(42)  # For reproducible results
    
    results = compare_methods_for_tft_suitability()
    provide_tft_optimization_recommendations(results)