"""Mass-conserving consensus readout, frozen R1. Takes no class labels."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import softmax


def proposals(views, mask, chunk=256):
    mask = np.asarray(mask, bool)
    n, v = mask.shape
    counts = mask.sum(1)
    assert len(views) == v and counts.min() > 0
    p = csr_matrix((n, n), dtype=np.float64)
    for j, x in enumerate(views):
        ids = np.flatnonzero(mask[:, j])
        k = min(20, len(ids) - 1)
        if k < 1:
            continue
        z = np.asarray(x[ids], dtype=np.float64)
        assert np.isfinite(z).all()
        z /= np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-9)
        rows = []
        cols = []
        data = []
        for lo in range(0, len(z), chunk):
            pos = np.arange(lo, min(lo + chunk, len(z)))
            cost = -(z[pos] @ z.T)
            r = np.arange(len(pos))
            cost[r, pos] = np.inf
            idx = np.argpartition(cost, k - 1, axis=1)[:, :k].copy()
            top = cost[r[:, None], idx]
            cut = top.max(1, keepdims=True)
            # A boundary tie is settled by original row number.
            for a in np.flatnonzero((cost == cut).sum(1) > (top == cut).sum(1)):
                best = np.flatnonzero(cost[a] < cut[a])
                idx[a] = np.r_[best, np.flatnonzero(cost[a] == cut[a])[: k - len(best)]]
            idx.sort(axis=1)
            val = softmax(-cost[r[:, None], idx], axis=1) / counts[ids[pos], None]
            rows.append(np.repeat(ids[pos], k))
            cols.append(ids[idx].ravel())
            data.append(val.ravel())
        p += csr_matrix(
            tuple([np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))]),
            shape=(n, n),
        )
    return p


def mass(p):
    return np.asarray(p.sum(axis=1)).ravel()


def transfer(b, u):
    row = mass(b)
    col = mass(b.T)
    v = b.T @ u
    v[col > 0] /= col[col > 0, None]
    return (1 - row[:, None]) * u + b @ v


def readout(p, u):
    b = p.minimum(p.T).tocsr()
    return transfer(b, u)
