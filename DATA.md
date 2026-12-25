# UCI example data

**Source.** Robert Duin, [Multiple Features](https://doi.org/10.24432/C5HC70), UCI Machine Learning Repository. The [repository record](https://archive.ics.uci.edu/dataset/72/multiple+features) specifies [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). These terms cover the source data and the derived example data. This attribution does not assign a license to the research code.

## What was changed

The source describes six feature families. The UCI benchmark used in this manuscript contains three. We retain all three matrices from that benchmark in the original order and precision. The task is clustering 2,000 handwritten digits with ten known clusters.

| Key | Feature family | Shape |
|---|---|---|
| X0 | Pixel averages, mfeat-pix | 2000 × 240 |
| X1 | Fourier coefficients, mfeat-fou | 2000 × 76 |
| X2 | Morphological features, mfeat-mor | 2000 × 6 |
| mask | Boolean observation indicators | 2000 × 3 |

Each file in `data/UCI/mr_*/mask_*.npz` contains only these four keys. A true mask entry means observed. Synthetic missing rows have been replaced with zeros. Use the mask to distinguish these from genuine zeros. The label vector `data/UCI/y.npy` is stored separately and read only in the evaluator during a fit. The canonical file and its private path metadata are unnecessary.

## Missingness

We follow the missing-object protocol of [FreeCSL](https://github.com/zoyadai/2025_CVPR_FreeCSL/tree/77bcf202cd1434984b0aff712e3778b1467cb888). For each seed 0 through 4, permute the objects with NumPy RandomState. Keep the first 90%, 70%, 50% or 30% complete. For each other object, draw two view indices with replacement and hide the indicated views. Restore canonical order. Each incomplete object retains one or two views.

| Incomplete objects | Complete | Incomplete | Masks |
|---|---:|---:|---:|
| 10% | 1,800 | 200 | 5 |
| 30% | 1,400 | 600 | 5 |
| 50% | 1,000 | 1,000 | 5 |
| 70% | 600 | 1,400 | 5 |

`imvfc/masks.py` regenerates each mask without reading labels. The manifest records both the original file identifiers and the hashes of the distributed masked archives. `python reproduce.py --check-data` verifies the distributed hashes, shapes, observation counts, zero-filled rows and exact equality of every regenerated mask. It never rewrites the examples.
