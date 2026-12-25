"""Fit the UCI example and verify each score against the Neurocomputing manuscript."""

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import scipy
import sklearn
import torch
from imvfc import fit
from imvfc.masks import generate_case

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "UCI"
RATES = (0.1, 0.3, 0.5, 0.7)
METRICS = ("acc", "nmi", "ari", "purity")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify_file(path, digest):
    require(
        hashlib.sha256(path.read_bytes()).hexdigest() == digest,
        f"Checksum mismatch for {path}",
    )


def load_case(rate, seed, manifest):
    name = f"mr_{rate:.1f}/mask_{seed}.npz"
    spec = manifest["cases"][name]
    verify_file(DATA / name, spec["archive_sha256"])
    with np.load(DATA / name, allow_pickle=False) as z:
        require(set(z.files) == {"mask", "X0", "X1", "X2"}, "Unexpected training data")
        mask = z["mask"]
        views = [z[f"X{i}"] for i in range(3)]
    require(
        [x.shape for x in views] == [(2000, 240), (2000, 76), (2000, 6)],
        "Wrong UCI views",
    )
    require(all(x.dtype == np.float64 for x in views), "Unexpected feature dtype")
    require(mask.dtype == np.bool_ and mask.shape == (2000, 3), "Invalid mask")
    require(
        hashlib.sha256(mask.tobytes()).hexdigest() == spec["mask_bytes_sha256"],
        "Mask changed",
    )
    require(
        np.array_equal(mask, generate_case(2000, 3, rate, seed)["mask"]),
        "Mask regeneration failed",
    )
    require(
        (~mask.all(1)).sum() == int(rate * 2000)
        and mask.any(1).all()
        and mask.any(0).all(),
        "Invalid missingness",
    )
    require(
        all(not x[~mask[:, j]].any() for j, x in enumerate(views)),
        "Hidden input is nonzero",
    )
    return views, mask


def read_rows(name):
    with (ROOT / "reference" / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(rate, seed, labels, manifest):
    # Neither y nor the reference tables are inputs to the clustering routine.
    from evaluation import evaluate_labels

    verify_file(DATA / "y.npy", manifest["evaluation_y_sha256"])
    y = np.load(DATA / "y.npy", allow_pickle=False)
    scores = evaluate_labels(y, labels)
    (ref,) = [
        r
        for r in read_rows("folds.csv")
        if float(r["rate"]) == rate and int(r["mask_seed"]) == seed
    ]
    errors = {k: abs(scores[k] - float(ref[k])) for k in METRICS}
    require(
        all(e <= 1e-10 for e in errors.values()),
        f"Fold mismatch at {rate:.1f}, seed {seed}. Absolute errors {errors}",
    )
    return dict(rate=rate, mask_seed=seed, **scores)


def summarize(rows, rates):
    paper = read_rows("paper.csv")
    output = []
    for rate in rates:
        group = [row for row in rows if row["rate"] == rate]
        require(
            sorted(r["mask_seed"] for r in group) == list(range(5)),
            "Need each mask exactly once",
        )
        for k in METRICS:
            values = 100 * np.array([r[k] for r in group])
            mean, sd = values.mean(), values.std(ddof=1)
            (ref,) = [r for r in paper if float(r["rate"]) == rate and r["metric"] == k]
            require(
                (f"{mean:.2f}", f"{sd:.2f}")
                == (ref["mean_percent"], ref["sd_percent"]),
                f"Table mismatch at {rate:.1f}, {k}",
            )
            output.append(
                dict(
                    rate=rate,
                    metric=k,
                    mean_percent=f"{mean:.2f}",
                    sd_percent=f"{sd:.2f}",
                )
            )
            print(f"{rate:3.0%}   {k.upper():6}  {mean:.2f} +/- {sd:.2f}   PASS")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rate", type=float, choices=RATES, help="Run all five masks at one rate"
    )
    parser.add_argument(
        "--check-data", action="store_true", help="Check the example without fitting"
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="New output directory, defaults to a timestamped folder",
    )
    args = parser.parse_args()
    rates = RATES if args.rate is None else (args.rate,)
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    require(
        manifest["init_seed"] == 0
        and manifest["initialization"] == "shared_cluster"
        and manifest["n_clusters"] == 10
        and manifest["dataset"] == "UCI",
        "Wrong run specification",
    )
    if args.check_data:
        for rate in rates:
            for seed in range(5):
                load_case(rate, seed, manifest)
        verify_file(DATA / "y.npy", manifest["evaluation_y_sha256"])
        print(
            f"PASS. Verified {len(rates) * 5} synthetic cases and the separate evaluation labels."
        )
        return
    out = args.out or (ROOT / "runs" / time.strftime("%Y%m%d-%H%M%S"))
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    versions = dict(
        python=sys.version,
        os=platform.system(),
        torch=torch.__version__,
        numpy=np.__version__,
        scipy=scipy.__version__,
        sklearn=sklearn.__version__,
        device="cpu",
        threads=torch.get_num_threads(),
        rates=rates,
    )
    (out / "environment.json").write_text(
        json.dumps(versions, indent=2), encoding="utf-8"
    )
    print(f"Writing fits to {out}", flush=True)
    rows = []
    t0 = time.perf_counter()
    # Validate each mask 0 before progressing to the remaining four masks.
    for seed in range(5):
        for rate in rates:
            views, mask = load_case(rate, seed, manifest)
            tag = f"mr_{rate:.1f}_mask_{seed}"
            result = fit(views, mask, 10, strategy="shared_cluster")
            require(
                all(
                    result.diagnostics["config"][k] == v
                    for k, v in manifest["parameters"].items()
                ),
                "Configuration differs from manuscript",
            )
            np.savez_compressed(
                out / (tag + ".npz"), membership=result.membership, labels=result.labels
            )
            (out / (tag + ".json")).write_text(
                json.dumps(
                    dict(trace=result.trace, diagnostics=result.diagnostics),
                    indent=2,
                    allow_nan=False,
                ),
                encoding="utf-8",
            )
            rows.append(evaluate(rate, seed, result.labels, manifest))
            write_rows(out / "folds.csv", rows)
            print(
                f"[{len(rows):02d}/{5 * len(rates)}] {tag}  30 steps, four scores verified",
                flush=True,
            )
    summary = summarize(rows, rates)
    write_rows(out / "summary.csv", summary)
    print(
        f"PASS. {len(rows)} fits and {len(summary)} manuscript cells in {time.perf_counter() - t0:.1f} s."
    )


if __name__ == "__main__":
    main()
