"""Canonicalize the row order of independent prototypes. Do not reorder feature columns or objects."""
import numpy as np
import torch


def order_independent_centers(centers):
    if centers.ndim != 2 or not bool(torch.isfinite(centers).all()):
        raise ValueError("Expected finite centers in a two-dimensional tensor")
    if not centers.shape[1]:
        raise ValueError("No features")
    # lexsort uses the last key first. Preserve the original feature priority.
    a = centers.detach().cpu().numpy()
    idx = np.lexsort(a.T[::-1])
    return centers.index_select(
        0, torch.as_tensor(idx, dtype=torch.long, device=centers.device)
    )
