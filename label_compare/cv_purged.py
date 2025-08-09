# cv_purged.py
from typing import List, Tuple
import numpy as np

def purged_splits(n: int, n_splits: int = 4, embargo: int = 5) -> List[Tuple[np.ndarray,np.ndarray]]:
    """
    Generates sequential train/test splits with embargo on both sides of the test block.
    Each split takes a contiguous test block; train uses all indices before it minus embargo.
    """
    n_splits = max(2, int(n_splits))
    fold_size = n // (n_splits + 1)  # keep a buffer so train isn't empty
    splits = []
    for k in range(n_splits):
        test_start = (k+1) * fold_size
        test_end   = min(test_start + fold_size, n)
        tr_end     = max(0, test_start - embargo)
        tr_idx = np.arange(0, tr_end, dtype=int)
        te_idx = np.arange(test_start, test_end, dtype=int)
        if len(tr_idx) == 0 or len(te_idx) == 0: 
            continue
        splits.append((tr_idx, te_idx))
    return splits 