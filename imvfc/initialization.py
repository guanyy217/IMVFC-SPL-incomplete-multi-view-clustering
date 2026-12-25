"""Observed-only normalization, cross-view donors and shared or per-view k-means."""

import numpy as np
import torch

from .seeds import validate_seed
from .stream import KMeansStream


def _normalize_rows(x: torch.Tensor, eps: float) -> torch.Tensor:
    return x / torch.linalg.vector_norm(x, dim=1, keepdim=True).clamp_min(eps)


def _squared_distances(x: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
    """Return N by C squared Euclidean distances without a 3-D tensor."""
    x2 = torch.sum(x * x, dim=1, keepdim=True)
    c2 = torch.sum(centers * centers, dim=1).unsqueeze(0)
    return (x2 + c2 - 2.0 * (x @ centers.T)).clamp_min(0.0)


def _preprocess_safe_views(
    views: list[np.ndarray],
    observed: np.ndarray,
    device: torch.device,
    dtype: torch.dtype,
    eps: float,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    n, v_count = observed.shape
    if len(views) != v_count:
        raise ValueError("view count and mask width differ")
    tensors: list[torch.Tensor] = []
    masks: list[torch.Tensor] = []
    for v, raw in enumerate(views):
        arr = np.asarray(raw)
        if arr.ndim != 2 or arr.shape[0] != n:
            raise ValueError(f"view {v} must have shape [n_samples, n_features]")
        mask_np = np.asarray(observed[:, v], dtype=bool)
        if not np.any(mask_np):
            raise ValueError(f"view {v} has no observed rows")
        if np.any(np.asarray(arr[~mask_np]) != 0):
            raise ValueError(f"view {v} contains nonzero hidden rows")
        x = torch.as_tensor(arr, dtype=dtype, device=device).clone()
        mask = torch.as_tensor(mask_np, dtype=torch.bool, device=device)
        x[mask] = _normalize_rows(x[mask], eps)
        x[~mask] = 0.0
        tensors.append(x)
        masks.append(mask)
    return tensors, masks


def _cross_view_graph_initialization(
    x_observed: list[torch.Tensor],
    masks: list[torch.Tensor],
    graph_k: int,
    chunk_size: int,
    eps: float,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Initialize missing rows from K cross-view neighbors on the active device."""
    n = x_observed[0].shape[0]
    v_count = len(x_observed)
    completed = [x.clone() for x in x_observed]
    support = [
        torch.ones(n, dtype=x_observed[0].dtype, device=x_observed[0].device)
        for _ in range(v_count)
    ]

    for target in range(v_count):
        target_obs = masks[target]
        missing_idx = torch.where(~target_obs)[0]
        observed_idx = torch.where(target_obs)[0]
        mean_row = _normalize_rows(
            x_observed[target][observed_idx].mean(dim=0, keepdim=True), eps
        )[0]
        support[target][missing_idx] = 0.0
        if missing_idx.numel() == 0:
            continue
        k_use = min(int(graph_k), max(n - 1, 1))
        for start in range(0, int(missing_idx.numel()), int(chunk_size)):
            query = missing_idx[start : start + int(chunk_size)]
            sim_sum = torch.zeros(
                (query.numel(), n),
                dtype=x_observed[0].dtype,
                device=x_observed[0].device,
            )
            sim_count = torch.zeros_like(sim_sum)
            for source in range(v_count):
                if source == target:
                    continue
                q_valid = masks[source][query]
                if not bool(torch.any(q_valid)):
                    continue
                valid = q_valid[:, None] & masks[source][None, :]
                similarity = x_observed[source][query] @ x_observed[source].T
                sim_sum += torch.where(valid, similarity, torch.zeros_like(similarity))
                sim_count += valid.to(sim_sum.dtype)
            similarity = torch.where(
                sim_count > 0,
                sim_sum / sim_count.clamp_min(1.0),
                torch.full_like(sim_sum, -torch.inf),
            )
            similarity[
                torch.arange(query.numel(), device=query.device), query
            ] = -torch.inf
            # Break a tie at the donor cutoff by canonical row index.
            neighbors = torch.argsort(similarity, dim=1, descending=True, stable=True)[
                :, :k_use
            ]
            values = similarity.gather(1, neighbors)
            finite = torch.isfinite(values)
            safe_values = torch.where(finite, values, torch.full_like(values, -1e4))
            relation_weight = torch.softmax(safe_values, dim=1) * finite.to(
                values.dtype
            )
            relation_weight /= relation_weight.sum(dim=1, keepdim=True).clamp_min(eps)
            donor_valid = target_obs[neighbors]
            donor_weight = relation_weight * donor_valid.to(relation_weight.dtype)
            rho = donor_weight.sum(dim=1)
            donor = torch.sum(
                donor_weight[:, :, None] * x_observed[target][neighbors], dim=1
            )
            donor /= rho[:, None].clamp_min(eps)
            initialized = (1.0 - rho[:, None]) * mean_row[None, :] + rho[
                :, None
            ] * donor
            completed[target][query] = _normalize_rows(initialized, eps)
            support[target][query] = rho
    return completed, support


def _kmeans_plus_plus(
    x: torch.Tensor,
    n_clusters: int,
    generator: KMeansStream,
    eps: float,
) -> torch.Tensor:
    n = x.shape[0]
    centers = [x[generator.index(n)]]
    closest = _squared_distances(x, centers[0][None, :])[:, 0]
    for _ in range(1, n_clusters):
        probs = closest.clamp_min(0.0)
        if bool(probs.sum() <= eps):
            idx = generator.index(n)
        else:
            idx = generator.sample(probs / probs.sum())
        centers.append(x[idx])
        closest = torch.minimum(closest, _squared_distances(x, x[idx][None, :])[:, 0])
    return torch.stack(centers, dim=0)


def _torch_kmeans(
    x: torch.Tensor,
    n_clusters: int,
    seed: int,
    restarts: int,
    iterations: int,
    eps: float,
) -> torch.Tensor:
    validate_seed(seed, "_torch_kmeans.seed")
    generator = KMeansStream(seed)
    best_labels: torch.Tensor | None = None
    best_inertia: torch.Tensor | None = None
    for _ in range(int(restarts)):
        centers = _kmeans_plus_plus(x, n_clusters, generator, eps)
        labels = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
        for _ in range(int(iterations)):
            distance = _squared_distances(x, centers)
            labels_new = torch.argmin(distance, dim=1)
            sums = torch.zeros_like(centers)
            sums.index_add_(0, labels_new, x)
            counts = torch.bincount(labels_new, minlength=n_clusters).to(x.dtype)
            centers_new = sums / counts[:, None].clamp_min(1.0)
            centers = torch.where((counts > 0)[:, None], centers_new, centers)
            labels = labels_new
        inertia = _squared_distances(x, centers).gather(1, labels[:, None]).sum()
        if best_inertia is None or bool(inertia < best_inertia):
            best_inertia = inertia
            best_labels = labels.clone()
    if best_labels is None:
        raise RuntimeError("k-means initialization failed")
    return best_labels


def _centers_from_memberships(
    x: torch.Tensor,
    membership: torch.Tensor,
    weights: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    weighted = membership * weights[None, :]
    centers = (weighted @ x) / weighted.sum(dim=1, keepdim=True).clamp_min(eps)
    return _normalize_rows(centers, eps)


def _least_missing_indices(masks: list[torch.Tensor], n_clusters: int) -> torch.Tensor:
    """Select the least-incomplete rows needed for a label-free initialization."""
    missing_count = torch.stack([~mask for mask in masks], dim=1).sum(dim=1)
    selected: list[torch.Tensor] = []
    total = 0
    for count in range(len(masks) + 1):
        index = torch.where(missing_count == count)[0]
        if index.numel() == 0:
            continue
        selected.append(index)
        total += int(index.numel())
        if total >= n_clusters:
            break
    if not selected:
        raise RuntimeError("no samples are available for initialization")
    return torch.cat(selected)
