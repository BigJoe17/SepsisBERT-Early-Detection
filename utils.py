# utils.py
import numpy as np
import torch

def preprocess_window(X):
    """
    X: numpy array (8, 14) with NaNs
    Returns: torch tensor (1, 8, 28)
    """
    vals = np.nan_to_num(X, nan=0.0)
    mask = (~np.isnan(X)).astype(np.float32)
    X_seq = np.concatenate([vals, mask], axis=-1)
    return torch.tensor(X_seq, dtype=torch.float32).unsqueeze(0)
