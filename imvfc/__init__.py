"""IMVFC-SPL with self-paced recovery and reciprocal membership transfer."""

from dataclasses import dataclass

import numpy as np
from threadpoolctl import threadpool_limits

from .solver import ObservedStructureConfig as Config
from .solver import (
    fit_dual,
    fit_independent,
    fit_shared,
)
from .transfer import proposals, readout


@dataclass
class Fit:
    membership: np.ndarray
    trace: list
    diagnostics: dict

    @property
    def labels(self):
        return self.membership.argmax(axis=1)


def fit(views, observed, n_clusters, strategy="shared_cluster"):
    """Fit from observed rows only. The example uses init 0 and float64 on CPU."""
    mask = np.asarray(observed)
    if mask.ndim != 2 or mask.dtype != np.bool_ or mask.shape[1] != len(views):
        raise ValueError(
            "Expected a boolean observation matrix with one column per view"
        )
    if not mask.any(0).all() or not mask.any(1).all():
        raise ValueError("Each view and each sample require at least one observation")
    if not 2 <= n_clusters <= len(mask):
        raise ValueError("Invalid cluster count")
    for j, x in enumerate(views):
        if x.ndim != 2 or x.shape[0] != len(mask) or not np.isfinite(x).all():
            raise ValueError(f"Invalid feature matrix for view {j}")
        if np.any(x[~mask[:, j]] != 0):
            raise ValueError(f"View {j} contains hidden features")
    branches = {
        "shared_cluster": fit_shared,
        "independent_view": fit_independent,
        "objective_dual": fit_dual,
    }
    if strategy not in branches:
        raise ValueError("Unknown initialization strategy")
    chosen = strategy
    if mask.all(1).sum() < n_clusters:
        chosen = "independent_view"
    cfg = Config(n_clusters=n_clusters, device="cpu", dtype="float64", seed=0)
    result = branches[chosen](views, mask, cfg)
    u = result.consensus
    if len(result.trace) != cfg.max_iter or not np.isfinite(u).all():
        raise RuntimeError("Solver did not finish with finite memberships")
    with threadpool_limits(1, user_api="blas"):
        z = readout(proposals(views, mask), u)
    if not np.isfinite(z).all() or z.min() < -1e-10 or np.max(abs(z.sum(1) - 1)) > 1e-8:
        raise RuntimeError("Invalid output membership")
    if np.max(abs(z.sum(0) - u.sum(0))) > 1e-7:
        raise RuntimeError("Cluster mass changed during reciprocal transfer")
    result.diagnostics.update(requested_strategy=strategy, executed_strategy=chosen)
    return Fit(z, result.trace, result.diagnostics)
