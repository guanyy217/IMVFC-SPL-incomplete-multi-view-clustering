# IMVFC-SPL

**[学生交接说明 · 全文重写、逐图重画和实验复核](HANDOFF.md)**

> **Version note.** The UCI scores below use a fixed shared start from an earlier journal draft. The four figures reproduce the shared conference draft. The two drafts use different initialization rules. We are still checking the experimental results for the revised journal draft.

## Reproduce the figures

[绘图代码、数据和中文说明](figures/README.md) · [Plotting inputs and Python scripts](figures/)

Use a separate Python environment for the plotting dependencies. From the repository root, run

~~~bash
python -m pip install -r figures/requirements.txt
python figures/reproduce.py --out plots
~~~


**Self-paced recovery and reciprocal membership transfer for incomplete multi-view clustering**

[中文说明](README.zh-CN.md) · [Example data and attribution](DATA.md) · [Printed values](reference/paper.csv)

The offline example reproduces the **UCI entries in Tables 1–4 of an earlier Neurocomputing draft**. It contains the clustering algorithm, the evaluator and 20 ready-to-run incomplete multi-view datasets derived from one UCI benchmark. No model downloads, external datasets or GPU are needed.

Run [`python rank_by_dataset.py`](rank_by_dataset.py) to compare the Figure 2 ranks with ranks computed after averaging the four missing rates within each dataset. This standard-library check uses the earlier conference scores. It performs no significance test.

## Reproduce the archived UCI example

Use a fresh Python 3.13 environment. The tested setup uses 64-bit Windows, CPython 3.13.9 and PyTorch 2.12.1 on CPU. Install the CPU wheel before the remaining packages.

```bash
python -m pip install torch==2.12.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python reproduce.py
```

To check the data only, run `python reproduce.py --check-data`. To reproduce all five masks at a single rate, run `python reproduce.py --rate 0.5`. The short offline tests run with `python -m unittest -v test_reproduction test_initialization`.

The runner creates a timestamped directory under `runs/`. Supply `--out PATH` to choose a new directory. Each fit produces memberships, predicted cluster indices, settings and a 30-step objective trace. The evaluator then reads the separate class labels and compares each score with [the fold-level record](reference/folds.csv) to an absolute tolerance of 1e-10 on the unit scale. It writes `folds.csv` and, after all five masks are present exactly once, `summary.csv`. Any discrepancy raises an error and returns a nonzero exit code.

## Reference values

Percentages are the mean ± sample standard deviation over masks 0–4, with initialization seed 0. ACC uses an optimal assignment, NMI uses arithmetic normalization, and ARI is adjusted for chance. The missing rate counts incomplete objects.

| Missing | ACC | NMI | ARI | Purity |
|---:|---:|---:|---:|---:|
| 10% | 84.28 ± 7.64 | 81.70 ± 3.28 | 76.75 ± 7.22 | 86.22 ± 5.88 |
| 30% | 77.79 ± 2.29 | 76.17 ± 1.57 | 68.95 ± 2.17 | 81.29 ± 1.14 |
| 50% | 81.53 ± 6.94 | 73.86 ± 2.65 | 69.03 ± 5.85 | 82.94 ± 5.02 |
| 70% | 79.71 ± 4.71 | 68.94 ± 3.17 | 64.02 ± 4.65 | 79.78 ± 4.62 |

## What runs

1. Load the three zero-filled feature matrices and boolean mask. Regenerate and check the mask, then normalize observed rows. [Initialization](imvfc/initialization.py) uses cross-view donors and shared k-means on the complete rows. Five k-means++ starts each run 50 Lloyd steps, with selection by inertia.
2. [Fit](imvfc/solver.py) with λc = 0.1, λr = 1, λg = 1, γ = 1 and 30 outer iterations in float64. A self-paced weight determines both the contribution of an imputed row to the objective and the fraction of its proposed recovery update that is accepted.
3. [Transfer](imvfc/transfer.py) memberships across reciprocal 20-nearest-neighbor proposals constructed from observed features. Check row normalization and conservation of the total membership of each cluster. Predict by maximum membership.
4. [Evaluate](evaluation.py) the resulting assignments. The class labels, reference metrics and any prior outputs are absent from the fit interface. The final check compares all 16 mean/SD pairs to two decimals, as printed in the tables.

The manuscript used CUDA for fitting and CPU for reciprocal transfer. The portable CPU example reconstructs the seed-0 sampling sequence for the UCI initializations with a [Philox stream](imvfc/stream.py). It resolves ties at the donor cutoff by original row order. It does not load saved partitions, prototypes or predictions. Exact numerical trajectories can differ between libraries or hardware. The checks concern the reported metrics.

## Use the algorithm

```python
import numpy as np
from imvfc import fit

with np.load("data/UCI/mr_0.3/mask_0.npz", allow_pickle=False) as case:
    views = [case[f"X{i}"] for i in range(3)]
    result = fit(views, case["mask"], n_clusters=10, strategy="shared_cluster")
print(result.membership.shape, result.labels.shape)
```

The implementation also includes independent per-view initialization and objective-based selection between feasible starts. The [dataset-specific choices](data/initialization.json) were informed by development evaluations and held fixed across rates and masks. The bundled end-to-end reproduction covers UCI only. Other datasets and third-party baseline implementations are outside this release.

## Which initialization does each result use?

- **Archived UCI example.** The [runner](reproduce.py) passes `strategy="shared_cluster"` explicitly. This remains the public API default. The four ACC values above differ from the conference table, which selected between feasible starts using the final training objective.
- **Conference version.** For the earlier behavior, use [the archived source](https://github.com/guanyy217/IMVFC-SPL-incomplete-multi-view-clustering/tree/0cf16e67a5d7d7b8f9c6f49caf76c8b2809c467c) and select `strategy="objective_dual"`. In that version, changing the IDs of the same initial prototypes could change the partition. The public UCI runner checks the fixed shared start only.
- **Corrected per-view start.** The current `independent_view` path fills empty slots by their order among empty slots, then [sorts the centers](imvfc/canonical.py) lexicographically before alignment. The `objective_dual` path uses this correction when trying the independent start. If fewer than `n_clusters` complete objects are available, the fallback also uses the corrected independent start.

The [regression tests](test_initialization.py) permute initial IDs in four synthetic examples and reverse IDs in a complete fit. They keep the observed rows and feature order fixed. This check establishes no accuracy gain. Use revised results only once the corresponding runs have been verified.
