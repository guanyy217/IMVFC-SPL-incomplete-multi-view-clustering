"""IMVFC-SPL objective, alternating updates and label-free initialization paths."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from time import perf_counter

import numpy as np
import torch

from .canonical import order_independent_centers
from .initialization import (
    _centers_from_memberships,
    _cross_view_graph_initialization,
    _least_missing_indices,
    _preprocess_safe_views,
    _squared_distances,
    _torch_kmeans,
)
from .seeds import validate_seed, validate_seed_fields


@dataclass(frozen=True)
class ObservedStructureConfig:
    n_clusters: int
    lambda_c: float = 0.1
    lambda_r: float = 1.0
    lambda_g: float = 1.0
    gamma: float = 1.0
    max_iter: int = 30
    seed: int = 0
    device: str = "cpu"
    dtype: str = "float64"
    # Prespecified numerical solver settings, not accuracy-selected parameters.
    kmeans_restarts: int = 5
    kmeans_iterations: int = 50
    consensus_steps: int = 20
    line_search_steps: int = 30
    permutation_chunk: int = 64
    solver_tol: float = 1e-7
    eps: float = 1e-9

    def validate(self):
        if self.n_clusters < 2 or self.max_iter < 1:
            raise ValueError("At least two clusters and one iteration required")
        if not all(
            np.isfinite(x)
            for x in [self.lambda_c, self.lambda_r, self.lambda_g, self.gamma]
        ):
            raise ValueError("Nonfinite model hyperparameter")
        if (
            self.lambda_c <= 0
            or self.lambda_r < 0
            or self.lambda_g < 0
            or self.gamma <= 0
        ):
            raise ValueError("Invalid model hyperparameters")
        if self.dtype not in {"float32", "float64"}:
            raise ValueError("dtype must be float32 or float64")
        if self.eps * self.n_clusters >= 1 or self.eps <= 0:
            raise ValueError("Invalid positive-simplex floor")
        if (
            min(
                self.kmeans_restarts,
                self.kmeans_iterations,
                self.consensus_steps,
                self.line_search_steps,
                self.permutation_chunk,
            )
            < 1
        ):
            raise ValueError("Numerical iteration budgets must be positive")


@dataclass
class ObservedStructureResult:
    labels: np.ndarray
    consensus: np.ndarray
    completed: list[np.ndarray]
    weights: np.ndarray
    permutations: list[np.ndarray]
    trace: list[dict]
    diagnostics: dict
    train_time_sec: float


def positive_simplex(x, eps):
    """Euclidean projection of rows onto {u >= eps, sum u = 1}."""
    width = x.shape[1]
    mass = 1.0 - width * eps
    z = x - eps
    ordered = torch.sort(z, dim=1, descending=True).values
    cumulative = ordered.cumsum(1) - mass
    ranks = torch.arange(1, width + 1, device=x.device, dtype=x.dtype)[None, :]
    support = ordered - cumulative / ranks > 0
    rho = support.sum(1).clamp_min(1) - 1
    theta = cumulative.gather(1, rho[:, None]) / (rho[:, None] + 1)
    return (z - theta).clamp_min(0) + eps


def geometry(centers, eps):
    relation = _squared_distances(centers, centers)
    relation.fill_diagonal_(0)
    c = len(centers)
    return relation / (relation.sum() / (c * (c - 1))).clamp_min(eps)


def initial_centers(x, count, seed, cfg):
    validate_seed(seed, "initial_centers.seed")
    ids = _torch_kmeans(
        x, count, seed, cfg.kmeans_restarts, cfg.kmeans_iterations, cfg.eps
    )
    z = torch.zeros((count, x.shape[1]), dtype=x.dtype, device=x.device)
    z.index_add_(0, ids, x)
    n = torch.bincount(ids, minlength=count).to(x.dtype)
    # Use the rank among empty components. Arbitrary cluster IDs cannot
    # determine the set of observed rows used to fill the empty slots.
    rank = n.eq(0).long().cumsum(0).sub(1).clamp_min(0)
    fallback = x[rank % len(x)]
    centers = torch.where(n[:, None] > 0, z / n[:, None].clamp_min(1), fallback)
    # Canonicalize before forming the identity and the greedy QAP starts.
    return order_independent_centers(centers)


def greedy_permutation(cost):
    """Deterministic device-resident feasible assignment, not Hungarian optimality."""
    c = len(cost)
    work = cost.clone()
    perm = torch.empty(c, dtype=torch.long, device=cost.device)
    for _ in range(c):
        flat = work.argmin()
        row, col = flat // c, flat % c
        perm[col] = row
        work[row, :] = torch.inf
        work[:, col] = torch.inf
    return perm


def permutation_values(perms, relation, reference, linear, quadratic, gram, weight):
    """Exact permutation-dependent part of the conditional objective."""
    c = relation.shape[0]
    cols = torch.arange(c, device=relation.device)[None, :]
    relation_p = relation[perms[:, :, None], perms[:, None, :]]
    gram_p = gram[perms[:, :, None], perms[:, None, :]]
    return (
        linear[perms, cols].sum(1)
        + (gram_p * quadratic[None, :, :]).sum((1, 2))
        + weight * ((relation_p - reference[None]) ** 2).mean((1, 2))
    )


def improve_permutation(
    perm, relation, reference, linear, quadratic, gram, weight, cfg, sweeps=1
):
    """Best improving pair swap per sweep; never claim global QAP optimality."""
    c = len(perm)
    pairs = torch.triu_indices(c, c, offset=1, device=perm.device).T
    value = permutation_values(
        perm[None], relation, reference, linear, quadratic, gram, weight
    )[0]
    for _ in range(sweeps):
        best_value, best_perm = value, perm
        for start in range(0, len(pairs), cfg.permutation_chunk):
            ij = pairs[start : start + cfg.permutation_chunk]
            candidates = perm[None].expand(len(ij), -1).clone()
            row = torch.arange(len(ij), device=perm.device)
            candidates[row, ij[:, 0]] = perm[ij[:, 1]]
            candidates[row, ij[:, 1]] = perm[ij[:, 0]]
            values = permutation_values(
                candidates, relation, reference, linear, quadratic, gram, weight
            )
            index = values.argmin()
            if bool(values[index] < best_value - cfg.solver_tol):
                best_value, best_perm = values[index], candidates[index].clone()
        if best_perm is perm:
            break
        perm, value = best_perm, best_value
    return perm


def losses(x, local, common, centers, perm, scale, cfg):
    prior = common[:, torch.argsort(perm)]
    cluster = (local * _squared_distances(x, centers)).sum(1) / scale
    kl = (
        local * (local.clamp_min(cfg.eps).log() - prior.clamp_min(cfg.eps).log())
    ).sum(1)
    residual = ((x - common @ centers[perm]) ** 2).sum(1) / scale
    return cluster + cfg.lambda_c * kl + cfg.lambda_r * residual


def data_objective(
    xs, locals_, common, centers, perms, scales, weights, relations, ref, cfg
):
    n = len(common)
    loss = sum(
        (
            weights[v]
            * losses(xs[v], locals_[v], common, centers[v], perms[v], scales[v], cfg)
        ).sum()
        / n
        for v in range(len(xs))
    )
    for v in range(len(xs)):
        if v != ref:
            rel = relations[v][perms[v][:, None], perms[v][None, :]]
            loss = loss + cfg.lambda_g * ((rel - relations[ref]) ** 2).mean()
    return loss


def update_local(x, common, centers, perm, scale, cfg):
    log_prior = common[:, torch.argsort(perm)].clamp_min(cfg.eps).log()
    logits = log_prior - _squared_distances(x, centers) / (scale * cfg.lambda_c)
    # The exact softmax solves the simplex-constrained distance + KL block.
    return torch.softmax(logits, dim=1)


def consensus_objective(common, xs, locals_, centers, perms, scales, weights, cfg):
    n = len(common)
    total = torch.zeros((), dtype=common.dtype, device=common.device)
    for v, x in enumerate(xs):
        a = weights[v]
        aligned = locals_[v][:, perms[v]]
        total -= cfg.lambda_c * (a[:, None] * aligned * common.log()).sum() / n
        total += (
            cfg.lambda_r
            * (a * ((common @ centers[v][perms[v]] - x) ** 2).sum(1)).sum()
            / (n * scales[v])
        )
    return total


def update_consensus(common, xs, locals_, centers, perms, scales, weights, cfg):
    u = common.clone()
    n = len(u)
    for _ in range(cfg.consensus_steps):
        grad = torch.zeros_like(u)
        for v, x in enumerate(xs):
            z = centers[v][perms[v]]
            a = weights[v][:, None]
            grad -= cfg.lambda_c * a * locals_[v][:, perms[v]] / u
            grad += (2 * cfg.lambda_r / scales[v]) * a * ((u @ z - x) @ z.T)
        # Objective is divided by n, so use the same scale for Armijo.
        grad /= n
        before = consensus_objective(
            u, xs, locals_, centers, perms, scales, weights, cfg
        )
        step = float(n)
        accepted = False
        for _ in range(cfg.line_search_steps):
            candidate = positive_simplex(u - step * grad, cfg.eps)
            delta = candidate - u
            after = consensus_objective(
                candidate, xs, locals_, centers, perms, scales, weights, cfg
            )
            if bool(after <= before + 1e-4 * (grad * delta).sum()):
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break
        u = candidate
        if bool(delta.abs().max() < cfg.solver_tol):
            break
    return u


def update_centers(x, local, common, perm, weight, cfg):
    aligned = common[:, torch.argsort(perm)]
    a = weight[:, None]
    diagonal = (a * local).sum(0)
    normal = torch.diag(diagonal) + cfg.lambda_r * (aligned.T @ (a * aligned))
    rhs = local.T @ (a * x) + cfg.lambda_r * (aligned.T @ (a * x))
    # Singular empty components have no unique minimizer. lstsq is a numerical
    # fallback only, not a learned ridge penalty or a changed model objective.
    try:
        answer = torch.linalg.solve(normal, rhs)
    except torch.linalg.LinAlgError:
        answer = torch.linalg.lstsq(normal, rhs).solution
    if not bool(torch.isfinite(answer).all()):
        raise FloatingPointError("Prototype normal equations produced nonfinite values")
    return answer


def update_recovery(x, local, common, centers, perm, weight, observed, cfg):
    optimum = (local @ centers + cfg.lambda_r * (common @ centers[perm])) / (
        1 + cfg.lambda_r
    )
    # Explicit damped minimization, not an alleged s-dependent exact optimum.
    candidate = (1 - weight[:, None]) * x + weight[:, None] * optimum
    return torch.where(observed[:, None], x, candidate)


def spl_state(error, observed, tau, eps):
    missing = ~observed
    weights = torch.ones_like(error)
    if not bool(missing.any()):
        return weights, error.new_zeros(()), error.new_ones(())
    threshold = torch.quantile(error[missing], tau)
    # Observed losses calibrate the logistic scale without ground-truth labels.
    sigma = torch.std(error[observed], unbiased=False).clamp_min(eps)
    weights[missing] = torch.sigmoid((threshold - error[missing]) / sigma)
    return weights, threshold, sigma


def fit_independent(safe_views, observed, cfg):
    validate_seed_fields(cfg)
    cfg.validate()
    started = perf_counter()
    device = torch.device(
        "cuda"
        if cfg.device == "auto" and torch.cuda.is_available()
        else ("cpu" if cfg.device == "auto" else cfg.device)
    )
    dtype = torch.float64 if cfg.dtype == "float64" else torch.float32
    mask_np = np.asarray(observed, dtype=bool)
    if mask_np.ndim != 2 or not mask_np.any(1).all():
        raise ValueError("Each sample must have an observed view")
    eps = max(cfg.eps, torch.finfo(dtype).eps)
    if eps != cfg.eps:
        cfg = replace(cfg, eps=eps)
    with torch.no_grad():
        xs, masks = _preprocess_safe_views(safe_views, mask_np, device, dtype, eps)
        n, v_count = mask_np.shape
        c = cfg.n_clusters
        ref = int(np.argmax(mask_np.sum(0)))  # Mask metadata only, not accuracy.
        centers, locals_, scales, relations = [], [], [], []
        for v in range(v_count):
            real = xs[v][masks[v]]
            z = initial_centers(real, c, cfg.seed + v, cfg)
            scale = ((real - real.mean(0)) ** 2).sum(1).mean().clamp_min(eps)
            local = torch.full((n, c), 1 / c, dtype=dtype, device=device)
            local[masks[v]] = torch.softmax(
                -_squared_distances(real, z) / (cfg.lambda_c * scale), dim=1
            )
            centers.append(z)
            scales.append(scale)
            locals_.append(local)
            relations.append(geometry(z, eps))
        perms = [torch.arange(c, device=device) for _ in range(v_count)]
        initial_structure_cost, initial_overlap = [], []
        zero = torch.zeros((c, c), dtype=dtype, device=device)
        for v in range(v_count):
            overlap = masks[v] & masks[ref]
            initial_overlap.append(int(overlap.sum()))
            if v != ref:
                signatures = torch.sort(relations[v], dim=1).values
                ref_signatures = torch.sort(relations[ref], dim=1).values
                profile_cost = (
                    (signatures[:, None, :] - ref_signatures[None, :, :]) ** 2
                ).mean(2)
                # Paired observations may help, but empty overlap is valid.
                pair_cost = -(locals_[v][overlap].T @ locals_[ref][overlap]) / max(
                    int(overlap.sum()), 1
                )
                proposal = greedy_permutation(cfg.lambda_g * profile_cost + pair_cost)
                starts = [perms[v], proposal]
                candidates = [
                    improve_permutation(
                        p,
                        relations[v],
                        relations[ref],
                        pair_cost,
                        zero,
                        zero,
                        cfg.lambda_g,
                        cfg,
                        sweeps=c,
                    )
                    for p in starts
                ]
                values = [
                    permutation_values(
                        p[None],
                        relations[v],
                        relations[ref],
                        pair_cost,
                        zero,
                        zero,
                        cfg.lambda_g,
                    )[0]
                    for p in candidates
                ]
                perms[v] = candidates[int(torch.stack(values).argmin())]
            initial_structure_cost.append(
                float(
                    (
                        (
                            relations[v][perms[v][:, None], perms[v][None, :]]
                            - relations[ref]
                        )
                        ** 2
                    ).mean()
                )
            )
        common = sum(
            locals_[v][:, perms[v]] * masks[v][:, None] for v in range(v_count)
        )
        common /= torch.stack(masks, 1).sum(1, keepdim=True)
        common = positive_simplex(common, eps)
        for v in range(v_count):
            # Generate missing rows through the learned target-view decoder.
            predicted = common @ centers[v][perms[v]]
            xs[v] = torch.where(masks[v][:, None], xs[v], predicted)
            locals_[v][~masks[v]] = common[:, torch.argsort(perms[v])][~masks[v]]
        weights = [
            torch.where(
                m,
                torch.ones(n, dtype=dtype, device=device),
                torch.zeros(n, dtype=dtype, device=device),
            )
            for m in masks
        ]
        trace = []
        for iteration in range(cfg.max_iter):
            tau = ((iteration + 1) / cfg.max_iter) ** cfg.gamma
            thresholds, sigmas = [], []
            for v in range(v_count):
                error = losses(
                    xs[v], locals_[v], common, centers[v], perms[v], scales[v], cfg
                )
                weights[v], kappa, sigma = spl_state(error, masks[v], tau, eps)
                thresholds.append(kappa)
                sigmas.append(sigma)
            stage_values = [
                data_objective(
                    xs,
                    locals_,
                    common,
                    centers,
                    perms,
                    scales,
                    weights,
                    relations,
                    ref,
                    cfg,
                )
            ]
            # One exact improving swap for each discrete alignment block.
            for v in range(v_count):
                if v == ref:
                    continue
                a = weights[v][:, None]
                kl_cost = -cfg.lambda_c * (locals_[v].T @ (a * common.log())) / n
                b = common.T @ (a * xs[v])
                linear = kl_cost - 2 * cfg.lambda_r / scales[v] * (centers[v] @ b.T) / n
                quadratic = cfg.lambda_r / scales[v] * (common.T @ (a * common)) / n
                gram = centers[v] @ centers[v].T
                perms[v] = improve_permutation(
                    perms[v],
                    relations[v],
                    relations[ref],
                    linear,
                    quadratic,
                    gram,
                    cfg.lambda_g,
                    cfg,
                )
            stage_values.append(
                data_objective(
                    xs,
                    locals_,
                    common,
                    centers,
                    perms,
                    scales,
                    weights,
                    relations,
                    ref,
                    cfg,
                )
            )
            for v in range(v_count):
                locals_[v] = update_local(
                    xs[v], common, centers[v], perms[v], scales[v], cfg
                )
            stage_values.append(
                data_objective(
                    xs,
                    locals_,
                    common,
                    centers,
                    perms,
                    scales,
                    weights,
                    relations,
                    ref,
                    cfg,
                )
            )
            common = update_consensus(
                common, xs, locals_, centers, perms, scales, weights, cfg
            )
            stage_values.append(
                data_objective(
                    xs,
                    locals_,
                    common,
                    centers,
                    perms,
                    scales,
                    weights,
                    relations,
                    ref,
                    cfg,
                )
            )
            for v in range(v_count):
                centers[v] = update_centers(
                    xs[v], locals_[v], common, perms[v], weights[v], cfg
                )
            stage_values.append(
                data_objective(
                    xs,
                    locals_,
                    common,
                    centers,
                    perms,
                    scales,
                    weights,
                    relations,
                    ref,
                    cfg,
                )
            )
            for v in range(v_count):
                xs[v] = update_recovery(
                    xs[v],
                    locals_[v],
                    common,
                    centers[v],
                    perms[v],
                    weights[v],
                    masks[v],
                    cfg,
                )
            stage_values.append(
                data_objective(
                    xs,
                    locals_,
                    common,
                    centers,
                    perms,
                    scales,
                    weights,
                    relations,
                    ref,
                    cfg,
                )
            )
            # Only scalar audit summaries leave the device during the loop.
            values = torch.stack(stage_values).cpu().tolist()
            regularizer = common.new_zeros(())
            for v in range(v_count):
                s = weights[v][~masks[v]].clamp(eps, 1 - eps)
                regularizer += (
                    sigmas[v] * (s * s.log() + (1 - s) * (1 - s).log())
                    - thresholds[v] * s
                ).sum() / n
            missing_weights = torch.cat([weights[v][~masks[v]] for v in range(v_count)])
            trace.append(
                dict(
                    iteration=iteration + 1,
                    pace=tau,
                    block_objectives=values,
                    max_block_increase=max(b - a for a, b in zip(values, values[1:])),
                    full_conditional_objective=values[-1] + float(regularizer),
                    mean_missing_weight=float(missing_weights.mean())
                    if len(missing_weights)
                    else 1.0,
                )
            )
            if not bool(torch.isfinite(common).all()) or not all(
                bool(torch.isfinite(x).all()) for x in xs
            ):
                raise FloatingPointError("Nonfinite training state")
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        diagnostics = dict(
            config=asdict(cfg),
            reference_view=ref,
            complete_samples=int(mask_np.all(1).sum()),
            observed_counts=mask_np.sum(0).tolist(),
            pairwise_overlap_to_reference=initial_overlap,
            initial_structural_distortion=initial_structure_cost,
            no_complete_donors_required=True,
            labels_used=False,
            hidden_features_received=False,
            training_device=str(device),
            tensor_host_transfers_during_updates=False,
            solver="alternating blocks; projected-gradient common partition; pair-swap permutations; no ADMM",
            assumptions="Common clusters must be observed and their normalized prototype geometries must admit an informative alignment. Symmetric or unrelated geometries need not be identifiable.",
            status="experimental candidate, not validated superiority",
        )
        return ObservedStructureResult(
            common.argmax(1).cpu().numpy(),
            common.cpu().numpy(),
            [x.cpu().numpy() for x in xs],
            torch.stack(weights, 1).cpu().numpy(),
            [p.cpu().numpy() for p in perms],
            trace,
            diagnostics,
            perf_counter() - started,
        )


PAIR_NEIGHBORS = 20
PAIR_CHUNK_SIZE = 2048


def _initialize(safe_views, mask_np, cfg, device, dtype, eps):
    observed_xs, masks = _preprocess_safe_views(safe_views, mask_np, device, dtype, eps)
    completed, support = _cross_view_graph_initialization(
        observed_xs, masks, PAIR_NEIGHBORS, PAIR_CHUNK_SIZE, eps
    )
    v_count = len(completed)
    n = len(completed[0])
    c = cfg.n_clusters
    fused = torch.cat([view / np.sqrt(v_count) for view in completed], dim=1)
    init_index = _least_missing_indices(masks, c)
    init_labels = _torch_kmeans(
        fused[init_index],
        c,
        cfg.seed,
        cfg.kmeans_restarts,
        cfg.kmeans_iterations,
        eps,
    )
    hard = torch.nn.functional.one_hot(init_labels, num_classes=c).to(dtype)
    centers, locals_, scales, relations = [], [], [], []
    for v in range(v_count):
        center = _centers_from_memberships(
            completed[v][init_index], hard.T, support[v][init_index], eps
        )
        real = observed_xs[v][masks[v]]
        scale = ((real - real.mean(0)) ** 2).sum(1).mean().clamp_min(eps)
        local = torch.softmax(
            -_squared_distances(completed[v], center) / (cfg.lambda_c * scale),
            dim=1,
        )
        centers.append(center)
        scales.append(scale)
        locals_.append(local)
        relations.append(geometry(center, eps))
    perms = [torch.arange(c, device=device) for _ in range(v_count)]
    common = sum(locals_[v] * masks[v][:, None] for v in range(v_count)) / torch.stack(
        masks, 1
    ).sum(1, keepdim=True)
    common = positive_simplex(common, eps)
    supported_missing = []
    xs = []
    for v in range(v_count):
        usable = (~masks[v]) & (support[v] > eps)
        fallback = common @ centers[v]
        view = torch.where(
            masks[v][:, None],
            observed_xs[v],
            torch.where(usable[:, None], completed[v], fallback),
        )
        decoded = update_local(view, common, centers[v], perms[v], scales[v], cfg)
        local_fallback = common
        locals_[v][~masks[v]] = torch.where(
            usable[~masks[v], None],
            decoded[~masks[v]],
            local_fallback[~masks[v]],
        )
        xs.append(view)
        supported_missing.append(int(usable.sum()))
    return (
        xs,
        masks,
        centers,
        locals_,
        scales,
        relations,
        perms,
        common,
        init_index,
        supported_missing,
    )


def fit_shared(safe_views, observed, cfg):
    validate_seed_fields(cfg)
    cfg.validate()
    started = perf_counter()
    device = torch.device(
        "cuda"
        if cfg.device == "auto" and torch.cuda.is_available()
        else ("cpu" if cfg.device == "auto" else cfg.device)
    )
    dtype = torch.float64 if cfg.dtype == "float64" else torch.float32
    mask_np = np.asarray(observed, dtype=bool)
    if mask_np.ndim != 2 or not mask_np.any(1).all():
        raise ValueError("Each sample must have an observed view")
    eps = max(cfg.eps, torch.finfo(dtype).eps)
    if eps != cfg.eps:
        cfg = replace(cfg, eps=eps)
    with torch.no_grad():
        (
            xs,
            masks,
            centers,
            locals_,
            scales,
            relations,
            perms,
            common,
            init_index,
            supported_missing,
        ) = _initialize(safe_views, mask_np, cfg, device, dtype, eps)
        n, v_count = mask_np.shape
        ref = int(np.argmax(mask_np.sum(0)))
        initial_overlap = [int((masks[v] & masks[ref]).sum()) for v in range(v_count)]
        initial_structure_cost = [
            float(((relations[v] - relations[ref]) ** 2).mean()) for v in range(v_count)
        ]
        weights = [
            torch.where(
                mask,
                torch.ones(n, dtype=dtype, device=device),
                torch.zeros(n, dtype=dtype, device=device),
            )
            for mask in masks
        ]
        trace = []
        for iteration in range(cfg.max_iter):
            tau = ((iteration + 1) / cfg.max_iter) ** cfg.gamma
            thresholds, sigmas = [], []
            for v in range(v_count):
                error = losses(
                    xs[v], locals_[v], common, centers[v], perms[v], scales[v], cfg
                )
                weights[v], kappa, sigma = spl_state(error, masks[v], tau, eps)
                thresholds.append(kappa)
                sigmas.append(sigma)
            stage_values = [
                data_objective(
                    xs,
                    locals_,
                    common,
                    centers,
                    perms,
                    scales,
                    weights,
                    relations,
                    ref,
                    cfg,
                )
            ]
            for v in range(v_count):
                if v == ref:
                    continue
                a = weights[v][:, None]
                kl_cost = -cfg.lambda_c * (locals_[v].T @ (a * common.log())) / n
                b = common.T @ (a * xs[v])
                linear = kl_cost - 2 * cfg.lambda_r / scales[v] * (centers[v] @ b.T) / n
                quadratic = cfg.lambda_r / scales[v] * (common.T @ (a * common)) / n
                gram = centers[v] @ centers[v].T
                perms[v] = improve_permutation(
                    perms[v],
                    relations[v],
                    relations[ref],
                    linear,
                    quadratic,
                    gram,
                    cfg.lambda_g,
                    cfg,
                )
            stage_values.append(
                data_objective(
                    xs,
                    locals_,
                    common,
                    centers,
                    perms,
                    scales,
                    weights,
                    relations,
                    ref,
                    cfg,
                )
            )
            for v in range(v_count):
                locals_[v] = update_local(
                    xs[v], common, centers[v], perms[v], scales[v], cfg
                )
            stage_values.append(
                data_objective(
                    xs,
                    locals_,
                    common,
                    centers,
                    perms,
                    scales,
                    weights,
                    relations,
                    ref,
                    cfg,
                )
            )
            common = update_consensus(
                common, xs, locals_, centers, perms, scales, weights, cfg
            )
            stage_values.append(
                data_objective(
                    xs,
                    locals_,
                    common,
                    centers,
                    perms,
                    scales,
                    weights,
                    relations,
                    ref,
                    cfg,
                )
            )
            for v in range(v_count):
                centers[v] = update_centers(
                    xs[v], locals_[v], common, perms[v], weights[v], cfg
                )
            stage_values.append(
                data_objective(
                    xs,
                    locals_,
                    common,
                    centers,
                    perms,
                    scales,
                    weights,
                    relations,
                    ref,
                    cfg,
                )
            )
            for v in range(v_count):
                xs[v] = update_recovery(
                    xs[v],
                    locals_[v],
                    common,
                    centers[v],
                    perms[v],
                    weights[v],
                    masks[v],
                    cfg,
                )
            stage_values.append(
                data_objective(
                    xs,
                    locals_,
                    common,
                    centers,
                    perms,
                    scales,
                    weights,
                    relations,
                    ref,
                    cfg,
                )
            )
            values = torch.stack(stage_values).cpu().tolist()
            regularizer = common.new_zeros(())
            for v in range(v_count):
                state = weights[v][~masks[v]].clamp(eps, 1 - eps)
                regularizer += (
                    sigmas[v] * (state * state.log() + (1 - state) * (1 - state).log())
                    - thresholds[v] * state
                ).sum() / n
            missing_weights = torch.cat([weights[v][~masks[v]] for v in range(v_count)])
            trace.append(
                dict(
                    iteration=iteration + 1,
                    pace=tau,
                    block_objectives=values,
                    max_block_increase=max(b - a for a, b in zip(values, values[1:])),
                    full_conditional_objective=values[-1] + float(regularizer),
                    mean_missing_weight=float(missing_weights.mean())
                    if len(missing_weights)
                    else 1.0,
                )
            )
            if not bool(torch.isfinite(common).all()) or not all(
                bool(torch.isfinite(x).all()) for x in xs
            ):
                raise FloatingPointError("Nonfinite training state")
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        diagnostics = dict(
            config=asdict(cfg),
            reference_view=ref,
            complete_samples=int(mask_np.all(1).sum()),
            shared_cluster_initialization=True,
            initialization_row_count=int(len(init_index)),
            observed_counts=mask_np.sum(0).tolist(),
            pairwise_overlap_to_reference=initial_overlap,
            pair_neighbor_count=PAIR_NEIGHBORS,
            pair_supported_missing=supported_missing,
            initial_structural_distortion=initial_structure_cost,
            complete_donors_required=False,
            pair_donor_enhancement_optional=True,
            labels_used=False,
            hidden_features_received=False,
            training_device=str(device),
            tensor_host_transfers_during_updates=False,
            solver="alternating blocks; projected-gradient common partition; pair-swap permutations; no ADMM",
            status="shared_cluster",
        )
        return ObservedStructureResult(
            common.argmax(1).cpu().numpy(),
            common.cpu().numpy(),
            [x.cpu().numpy() for x in xs],
            torch.stack(weights, 1).cpu().numpy(),
            [perm.cpu().numpy() for perm in perms],
            trace,
            diagnostics,
            perf_counter() - started,
        )


def _final_data_objective(result: ObservedStructureResult) -> float:
    return float(result.trace[-1]["block_objectives"][-1])


def fit_dual(safe_views, observed, cfg):
    validate_seed_fields(cfg)
    cfg.validate()
    started = perf_counter()
    mask = np.asarray(observed, dtype=bool)
    complete_count = int(mask.all(axis=1).sum())

    independent = fit_independent(safe_views, observed, cfg)
    if complete_count < cfg.n_clusters:
        independent.diagnostics.update(
            initialization_branch="independent_view",
            initialization_selection="shared start infeasible",
            candidate_data_objectives={
                "independent_view": _final_data_objective(independent)
            },
            labels_used_for_initialization_selection=False,
        )
        independent.train_time_sec = perf_counter() - started
        return independent

    shared = fit_shared(safe_views, observed, cfg)
    candidates = {
        "independent_view": _final_data_objective(independent),
        "shared_cluster": _final_data_objective(shared),
    }
    if candidates["independent_view"] <= candidates["shared_cluster"]:
        selected = independent
        branch = "independent_view"
    else:
        selected = shared
        branch = "shared_cluster"
    selected.diagnostics.update(
        initialization_branch=branch,
        initialization_selection="minimum final conditional data objective",
        candidate_data_objectives=candidates,
        labels_used_for_initialization_selection=False,
        shared_initialization_feasible=True,
    )
    selected.train_time_sec = perf_counter() - started
    return selected
