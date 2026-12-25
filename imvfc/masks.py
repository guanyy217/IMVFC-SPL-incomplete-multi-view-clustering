"""Generate the fixed incomplete-object protocol in canonical order."""

import numpy as np

from .seeds import validate_seed


def generate_case(n_samples: int, n_views: int, rate: float, seed: int) -> dict:

    validate_seed(seed, "mask_seed")
    if n_samples < 1 or n_views < 2 or not 0 <= rate < 1:
        raise ValueError("Need N >= 1, V >= 2 and 0 <= missing rate < 1")
    # Keep the literal official arithmetic and the legacy NumPy random stream.
    complete_count = int(((10 - 10 * rate) / 10) * n_samples)
    if complete_count < 1:
        raise ValueError("This rate leaves no fully observed sample")
    rng = np.random.RandomState(seed)
    permutation = rng.permutation(n_samples)
    shuffled = np.ones((n_samples, n_views), dtype=bool)
    for index in range(complete_count, n_samples):
        missing = rng.randint(0, high=n_views, size=n_views - 1)
        shuffled[index, missing] = False
    mask = np.empty_like(shuffled)
    mask[permutation] = shuffled
    return {
        "mask": mask,
        "permutation": permutation.astype(np.int64),
        "inverse_permutation": np.argsort(permutation).astype(np.int64),
        "complete_sample_count": complete_count,
    }
