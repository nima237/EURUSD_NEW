# data_ts.py
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler
from typing import Tuple, List, Optional
import importlib

def load_data(csv_path: str, labeler: str) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Load data and create labels using specified labeler.
    
    Args:
        csv_path: Path to CSV file
        labeler: Name of labeling method
    
    Returns:
        X: Features DataFrame
        y: Labels Series
    """
    # Load data
    df = pd.read_csv(csv_path)
    df['DATE'] = pd.to_datetime(df['DATE'])
    df = df.sort_values('DATE').set_index('DATE')
    
    # Check if this is the dataset_with_all_labels.csv file
    label_column = f'label_{labeler}'
    
    if label_column in df.columns:
        # Use pre-calculated labels from the dataset
        print(f"Using pre-calculated labels: {label_column}")
        y = df[label_column].copy()
        y.name = 'label'
    else:
        # Create labels using specified labeler
        try:
            labeler_module = importlib.import_module(f"labels.{labeler}")
            labels = labeler_module.build_labels(df)
            y = pd.Series(labels, index=df.index, name='label')
        except Exception as e:
            raise ValueError(f"Failed to load labeler '{labeler}': {e}")
    
    # Build features (all numeric columns except ALL label columns)
    X = df.select_dtypes(include=[np.number])
    
    # Remove ALL label columns to prevent data leakage
    label_columns_to_remove = [col for col in X.columns if col.startswith('label_')]
    if label_columns_to_remove:
        print(f"Removing label columns to prevent data leakage: {label_columns_to_remove}")
        X = X.drop(columns=label_columns_to_remove)
    
    # Also remove any 'label' column
    if 'label' in X.columns:
        X = X.drop(columns=['label'])
    
    # Drop rows with missing labels
    valid_idx = y.notna()
    X = X.loc[valid_idx]
    y = y.loc[valid_idx]
    
    print(f"Final dataset: {len(X)} samples, {len(X.columns)} features")
    print(f"Label distribution: {y.value_counts().to_dict()}")
    
    return X, y

def make_valid_indices(N: int, seq_len: int) -> np.ndarray:
    """
    Create valid indices for sequence data.
    
    Args:
        N: Total number of samples
        seq_len: Sequence length
    
    Returns:
        Valid indices where i >= seq_len-1 and i < N-1
    """
    return np.arange(seq_len-1, N-1)

def create_splits(X: pd.DataFrame, y: pd.Series, n_splits: int = 2, embargo: int = 2) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Create time-ordered splits with embargo periods.
    
    Args:
        X: Features DataFrame
        y: Labels Series
        n_splits: Number of splits
        embargo: Embargo period
    
    Returns:
        List of (train_idx, val_idx, test_idx) tuples
    """
    N = len(X)
    splits = []
    
    for i in range(n_splits):
        # Time-ordered split
        split_point = int(N * (i + 1) / n_splits)
        
        # Train: from start to split_point - embargo
        train_end = split_point - embargo
        train_idx = np.arange(0, train_end)
        
        # Val: 15% of train from tail
        val_size = int(len(train_idx) * 0.15)
        val_idx = train_idx[-val_size:]
        train_idx = train_idx[:-val_size]
        
        # Test: from split_point to end
        test_idx = np.arange(split_point, N)
        
        # Ensure we have valid splits and enough data
        if len(train_idx) > 100 and len(val_idx) > 20 and len(test_idx) > 100:
            splits.append((train_idx, val_idx, test_idx))
    
    # If no valid splits, create at least one
    if len(splits) == 0:
        # Create a simple 70/15/15 split
        train_end = int(N * 0.7)
        val_end = int(N * 0.85)
        
        train_idx = np.arange(0, train_end)
        val_idx = np.arange(train_end, val_end)
        test_idx = np.arange(val_end, N)
        
        splits.append((train_idx, val_idx, test_idx))
    
    return splits

def scale_df(df: pd.DataFrame, scaler) -> pd.DataFrame:
    """
    Scale DataFrame using fitted scaler.
    
    Args:
        df: DataFrame to scale
        scaler: Fitted StandardScaler
    
    Returns:
        Scaled DataFrame with same index and columns
    """
    arr = scaler.transform(df.values)
    return pd.DataFrame(arr, index=df.index, columns=df.columns)

class SeqDataset(Dataset):
    """Sequence dataset for time series prediction."""
    
    def __init__(self, X: pd.DataFrame, y: pd.Series, seq_len: int, 
                 valid_indices: Optional[np.ndarray] = None):
        """
        Initialize sequence dataset.
        
        Args:
            X: Features DataFrame
            y: Labels Series
            seq_len: Sequence length
            valid_indices: Optional valid indices (if None, computed automatically)
        """
        self.X = X.values
        self.y = y.values
        self.seq_len = seq_len
        
        if valid_indices is None:
            self.valid_indices = make_valid_indices(len(X), seq_len)
        else:
            self.valid_indices = valid_indices
    
    def __len__(self):
        return len(self.valid_indices)
    
    def __getitem__(self, idx):
        i = self.valid_indices[idx]
        
        # Get sequence [i-seq_len+1, i+1]
        X_seq = self.X[i-self.seq_len+1:i+1]
        y_next = self.y[i+1]  # Predict next step
        
        return torch.FloatTensor(X_seq), torch.LongTensor([y_next])

def create_datasets(X: pd.DataFrame, y: pd.Series, train_idx: np.ndarray, 
                   val_idx: np.ndarray, test_idx: np.ndarray, seq_len: int) -> Tuple[SeqDataset, SeqDataset, SeqDataset, StandardScaler]:
    """
    Create train/val/test datasets with proper scaling.
    
    Args:
        X: Features DataFrame
        y: Labels Series
        train_idx: Training indices
        val_idx: Validation indices
        test_idx: Test indices
        seq_len: Sequence length
    
    Returns:
        train_dataset, val_dataset, test_dataset, fitted_scaler
    """
    # Split data
    X_train = X.iloc[train_idx]
    X_val = X.iloc[val_idx]
    X_test = X.iloc[test_idx]
    
    y_train = y.iloc[train_idx]
    y_val = y.iloc[val_idx]
    y_test = y.iloc[test_idx]
    
    # Fit scaler on train only
    scaler = StandardScaler()
    scaler.fit(X_train)
    
    # Scale all splits
    X_train_scaled = scale_df(X_train, scaler)
    X_val_scaled = scale_df(X_val, scaler)
    X_test_scaled = scale_df(X_test, scaler)
    
    # Create valid indices for each split
    train_valid = make_valid_indices(len(X_train_scaled), seq_len)
    val_valid = make_valid_indices(len(X_val_scaled), seq_len)
    test_valid = make_valid_indices(len(X_test_scaled), seq_len)
    
    # Check for empty splits
    if len(train_valid) == 0 or len(val_valid) == 0 or len(test_valid) == 0:
        raise ValueError(f"Empty split detected: train={len(train_valid)}, val={len(val_valid)}, test={len(test_valid)}")
    
    # Adjust indices to account for original train_idx
    train_valid_adjusted = train_idx[train_valid]
    val_valid_adjusted = val_idx[val_valid]
    test_valid_adjusted = test_idx[test_valid]
    
    # Create datasets
    train_dataset = SeqDataset(X_train_scaled, y_train, seq_len, train_valid)
    val_dataset = SeqDataset(X_val_scaled, y_val, seq_len, val_valid)
    test_dataset = SeqDataset(X_test_scaled, y_test, seq_len, test_valid)
    
    # Log sizes
    print(f"  Train: {len(train_dataset)} sequences")
    print(f"  Val: {len(val_dataset)} sequences")
    print(f"  Test: {len(test_dataset)} sequences")
    
    # Verify no overlap
    train_set = set(train_valid_adjusted)
    val_set = set(val_valid_adjusted)
    test_set = set(test_valid_adjusted)
    
    assert len(train_set & val_set) == 0, "Train and val overlap"
    assert len(train_set & test_set) == 0, "Train and test overlap"
    assert len(val_set & test_set) == 0, "Val and test overlap"
    
    return train_dataset, val_dataset, test_dataset, scaler 

def create_datasets_from_arrays(X_train: np.ndarray, y_train: np.ndarray, 
                               X_val: np.ndarray, y_val: np.ndarray,
                               X_test: np.ndarray, y_test: np.ndarray, 
                               seq_len: int) -> Tuple[SeqDataset, SeqDataset, SeqDataset]:
    """
    Create datasets from pre-split arrays.
    
    Args:
        X_train, y_train: Training data
        X_val, y_val: Validation data  
        X_test, y_test: Test data
        seq_len: Sequence length
    
    Returns:
        train_dataset, val_dataset, test_dataset
    """
    # Convert to DataFrames for consistency
    train_df = pd.DataFrame(X_train, columns=[f'feature_{i}' for i in range(X_train.shape[1])])
    val_df = pd.DataFrame(X_val, columns=[f'feature_{i}' for i in range(X_val.shape[1])])
    test_df = pd.DataFrame(X_test, columns=[f'feature_{i}' for i in range(X_test.shape[1])])
    
    train_y = pd.Series(y_train, name='label')
    val_y = pd.Series(y_val, name='label')
    test_y = pd.Series(y_test, name='label')
    
    # Create datasets
    train_dataset = SeqDataset(train_df, train_y, seq_len)
    val_dataset = SeqDataset(val_df, val_y, seq_len)
    test_dataset = SeqDataset(test_df, test_y, seq_len)
    
    return train_dataset, val_dataset, test_dataset 