"""Recheck the earlier conference Figure 2, using two orders of aggregation.

Run python rank_by_dataset.py from the repository root. Only the Python
standard library and figures/data/rank_folds.csv are required. No training,
label loading, significance test or file writes are performed.
"""
import csv
import hashlib
from collections import defaultdict
from decimal import Decimal
from itertools import product
from pathlib import Path
from statistics import mean

FOLDS = Path(__file__).resolve().parent / "figures" / "data" / "rank_folds.csv"
DIGEST = "6431df8fe66d8b03043daf3fe50beeaac275d83cd7d2a3fcac89ec18b52355bc"
RATES = ("0.1", "0.3", "0.5", "0.7")
METRICS = ("acc", "nmi", "ari", "purity")
OURS = "uniform_R1"
METHODS = ("ANIMC", "MIMB", "SIMVC_SA", "UEAF", "FreeCSL", "CPSPAN", OURS)


def read_cells(path=FOLDS):
    """Use the 13 complete datasets already selected for Figure 2."""
    data = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("Expected the archived conference rank_folds.csv")
    groups = defaultdict(dict)
    for row in csv.DictReader(data.decode("utf-8-sig").splitlines()):
        key = row["dataset"], row["rate"], row["method"]
        mask = int(row["mask"])
        if row["init"] != "0" or mask in groups[key]:
            raise ValueError(f"Wrong seed or duplicate mask at {key}")
        groups[key][mask] = {m: Decimal(row[m]) * 100 for m in METRICS}
    datasets = sorted({d for d, _, _ in groups})
    if len(datasets) != 13 or set(groups) != set(product(datasets, RATES, METHODS)):
        raise ValueError("Expected all four rates and seven methods on 13 datasets")
    cells = {}
    for key, block in groups.items():
        if set(block) != set(range(5)):
            raise ValueError(f"Expected masks 0 to 4 for {key}")
        cells[key] = {m: mean(v[m] for v in block.values()) for m in METRICS}
    return datasets, cells


def ranks(values):
    # Match the figure's tie rule on the percentage scale. Higher scores win.
    scores = {m: round(x, 10) for m, x in values.items()}
    return {m: 1 + sum(y > x for y in scores.values())
            + (sum(y == x for y in scores.values()) - 1) / 2
            for m, x in scores.items()}


def compare(datasets, cells, metric):
    condition = {(d, r): ranks({m: cells[d, r, m][metric] for m in METHODS})
                 for d, r in product(datasets, RATES)}
    pooled = {d: {m: mean(cells[d, r, m][metric] for r in RATES)
                  for m in METHODS} for d in datasets}
    per_set = {d: ranks(row) for d, row in pooled.items()}
    rows = []
    for m in METHODS:
        gaps = [pooled[d][OURS] - pooled[d][m] for d in datasets]
        rows.append(dict(method=m, mean_score=mean(pooled[d][m] for d in datasets),
                         rank_52=mean(v[m] for v in condition.values()),
                         rank_13=mean(v[m] for v in per_set.values()),
                         wins=sum(x > 0 for x in gaps), ties=sum(x == 0 for x in gaps),
                         losses=sum(x < 0 for x in gaps)))
    return rows, pooled, per_set


def main():
    datasets, cells = read_cells()
    print("Conference Figure 2 only. Scores in percent, lower ranks are better.")
    print("Rank52 ranks each dataset-rate cell. Rank13 first averages the rates.")
    print("W/T/L compares IMVFC-SPL with the named method on dataset means.")
    for metric in METRICS:
        rows, pooled, _ = compare(datasets, cells, metric)
        print(f"\n{metric.upper():12s}   Score   Rank52   Rank13    W/T/L")
        for row in rows:
            name = row["method"]
            record = "{wins}/{ties}/{losses}".format(**row)
            if name == OURS:
                name, record = "IMVFC-SPL", "-"
            print(f"{name:12s} {row['mean_score']:7.3f} {row['rank_52']:8.5f}"
                  f" {row['rank_13']:8.5f}   {record}")
        if metric == "acc":
            print("\nDataset              IMVFC-SPL     ANIMC   Difference (pp)")
            for d, scores in pooled.items():
                a, b = scores[OURS], scores["ANIMC"]
                print(f"{d:20s} {a:9.4f} {b:9.4f} {a-b:+9.4f}")


if __name__ == "__main__":
    main()
