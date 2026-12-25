"""Post-fit evaluation, using the same four functions as the shared evaluator."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def _as_1d_labels(arr: np.ndarray) -> np.ndarray:
    labels = np.asarray(arr).reshape(-1)
    if labels.size == 0:
        raise ValueError("label array is empty")
    return labels


def clustering_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = _as_1d_labels(y_true)
    y_pred = _as_1d_labels(y_pred)
    if y_true.shape[0] != y_pred.shape[0]:
        raise ValueError(
            f"label length mismatch: {y_true.shape[0]} vs {y_pred.shape[0]}"
        )

    true_vals, true_idx = np.unique(y_true, return_inverse=True)
    pred_vals, pred_idx = np.unique(y_pred, return_inverse=True)
    n_true = len(true_vals)
    n_pred = len(pred_vals)
    confusion = np.zeros((max(n_true, n_pred), max(n_true, n_pred)), dtype=np.int64)
    np.add.at(confusion, (pred_idx, true_idx), 1)
    row_ind, col_ind = linear_sum_assignment(confusion.max() - confusion)
    return float(confusion[row_ind, col_ind].sum() / y_true.size)


def purity_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = _as_1d_labels(y_true)
    y_pred = _as_1d_labels(y_pred)
    if y_true.shape[0] != y_pred.shape[0]:
        raise ValueError(
            f"label length mismatch: {y_true.shape[0]} vs {y_pred.shape[0]}"
        )

    pred_vals = np.unique(y_pred)
    total = 0
    for pred in pred_vals:
        labels = y_true[y_pred == pred]
        if labels.size == 0:
            continue
        counts = np.bincount(np.unique(labels, return_inverse=True)[1])
        total += counts.max()
    return float(total / y_true.size)


def evaluate_labels(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = _as_1d_labels(y_true)
    y_pred = _as_1d_labels(y_pred)
    return {
        "acc": clustering_accuracy(y_true, y_pred),
        "nmi": float(normalized_mutual_info_score(y_true, y_pred)),
        "ari": float(adjusted_rand_score(y_true, y_pred)),
        "purity": purity_score(y_true, y_pred),
    }
