"""由逐折记录计算图 2–4 的每个绘图值，不读取预测标签或训练集。"""
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from itertools import product
from statistics import mean, stdev

import numpy as np
from scipy.stats import rankdata, studentized_range

RATES = ("0.1", "0.3", "0.5", "0.7")
METRICS = ("ACC", "NMI", "ARI", "Purity")
METHODS = {
    "ANIMC": "ANIMC", "MIMB": "MIMB", "SIMVC_SA": "SIMVC-SA",
    "UEAF": "UEAF", "FreeCSL": "FreeCSL", "CPSPAN": "CPSPAN",
    "uniform_R1": "IMVFC-SPL",
}
SETS = ("NGs", "BDGP", "BBC", "3source")
GRID_RATES = RATES[1:]
AXES = ("lambda_c", "lambda_r", "lambda_g")
TIMED = ("IMVFC-SPL", "CPSPAN", "GAVIM", "IMVFCM_DRL")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rows(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def write(path, values):
    with path.open("w", encoding="utf-8", newline="") as f:
        output = csv.DictWriter(f, fieldnames=list(values[0]), lineterminator="\n")
        output.writeheader()
        output.writerows(values)


def verify_inputs(data):
    # Normalize Git's LF/CRLF conversion. Whitespace within a data value still matters.
    checks = json.loads((data / "checksums.json").read_text(encoding="utf-8"))
    for name, expected in checks.items():
        digest = hashlib.sha256((data / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        require(digest == expected, f"Data file changed: {name}")
    masks = {}
    canonical = {}
    for x in rows(data / "masks.csv"):
        d = x["dataset"]
        key = (d, x["rate"], x["mask"])
        require(key not in masks, f"Repeated mask: {key}")
        desc = x["canonical_sha256"], x["n_samples"], x["n_views"]
        require(canonical.setdefault(d, desc) == desc, f"Inconsistent data: {d}")
        require(len(desc[0]) == len(x["mask_sha256"]) == 64, f"Invalid hash: {key}")
        masks[key] = x
    require(len(masks) == 275, "Mask index incomplete")
    return masks


def check_fold(x, masks):
    d = x["dataset"]
    r = x.get("rate", x.get("missing_rate"))
    i = x.get("mask", x.get("mask_seed"))
    meta = masks[d, r, i]
    require(x.get("init", x.get("init_seed")) == "0", f"Wrong seed: {d} {r} {i}")
    for field in ("n_samples", "n_views"):
        require(x.get(field, meta[field]) == meta[field], f"{field} differs: {d} {r} {i}")
    return int(i)


def five_scores(block, key):
    """输入为原始比例。先转换为百分数，样本标准差的分母为 4。"""
    require([i for i, _ in block] == list(range(5)), f"Need exactly masks 0..4: {key}")
    require(len({x["device"] for _, x in block}) == 1, f"Mixed devices: {key}")
    result = {}
    for metric in METRICS:
        col = metric.lower()
        values = [100 * float(x[col]) for _, x in block]
        lower = -100 if col == "ari" else 0
        require(all(lower - 1e-8 <= v <= 100 + 1e-8 for v in values), f"Bad {col}: {key}")
        result[col + "_mean_pct"] = mean(values)
        result[col + "_sample_sd_pp"] = stdev(values)
    return result


def connected_groups(ranks, cd):
    """每条横线取满足跨度条件的极大连续区间，不合并有重叠的组。"""
    names = sorted(ranks, key=lambda m: (ranks[m], m))
    result = []
    last = -1
    for i, m in enumerate(names):
        end = max(j for j, n in enumerate(names) if ranks[n] - ranks[m] < cd)
        if end > max(last, i):
            result.append(names[i:end + 1])
            last = end
    return result


def ranking(data, out, masks):
    """图 2。先筛完整库，按条件给七种方法排名，再平均各条件的名次。"""
    coverage = list(rows(data / "rank_coverage.csv"))
    complete = {(x["dataset"], x["rate"]): all(x[m] == "1" for m in METHODS)
                for x in coverage}
    names = sorted({d for d, _ in complete})
    require(len(complete) == len(coverage) == 64 and sum(complete.values()) == 57,
            "Coverage of the seven methods changed")
    selected = [d for d in names if all(complete[d, r] for r in RATES)]
    conditions = list(product(selected, RATES))
    group = defaultdict(list)
    for x in rows(data / "rank_folds.csv"):
        group[x["dataset"], x["rate"], x["method"]].append((check_fold(x, masks), x))
    require(len(conditions) == 52 and set(group) == set(product(selected, RATES, METHODS)),
            "Expected seven methods on 13 datasets at four rates")

    cells = {}
    for key, block in group.items():
        block.sort(key=lambda item: item[0])
        d, r, method = key
        cells[key] = dict(dataset=d, rate=r, method=METHODS[method],
                          device=block[0][1]["device"], **five_scores(block, key))
    write(out / "rank_cells.csv", [cells[k] for k in product(selected, RATES, METHODS)])

    k = len(METHODS)
    cd = float(studentized_range.ppf(.95, k, np.inf)) * math.sqrt(k*(k+1)/(12*len(conditions)))
    panels, groups = {}, {}
    details, summary, bars = [], [], []
    for metric in METRICS:
        # 数值在百分制下保留十位小数参与并列判断，不取论文表中的两位显示值。
        field = metric.lower() + "_mean_pct"
        scores = np.array([[round(cells[d, r, m][field], 10) for m in METHODS]
                           for d, r in conditions])
        ranks = rankdata(-scores, axis=1, method="average")
        require(np.all(ranks.sum(axis=1) == k*(k+1)/2), "Invalid rank sums")
        means = dict(zip(METHODS.values(), ranks.mean(axis=0), strict=True))
        panels[metric] = means
        groups[metric] = connected_groups(means, cd)
        for (d, r), row in zip(conditions, ranks, strict=True):
            details.append(dict(metric=metric, dataset=d, rate=r, **dict(zip(METHODS.values(), row))))
        for name, value in means.items():
            summary.append(dict(metric=metric, method=name, mean_rank=value, cd=cd))
        for i, names in enumerate(groups[metric], 1):
            bars.append(dict(metric=metric, group=i, methods="|".join(names),
                             first_rank=means[names[0]], last_rank=means[names[-1]]))
    write(out / "ranks.csv", details)
    write(out / "mean_ranks.csv", summary)
    write(out / "rank_groups.csv", bars)
    return panels, cd, groups


def joint_peak(cells, base, zero_proxy):
    """最大化总正确数。并列时优先靠近参考值，再按 (c,r,g) 的字典序。"""
    def criterion(point):
        distance = sum(abs(math.log10((value or zero_proxy) / ref))
                       for value, ref in zip(point, base))
        return -cells[point]["total_correct"], distance, point

    return min(cells, key=criterion)


def sensitivity(data, out, masks):
    """图 3。用完整网格选定一组三元值，取穿过该点的三条坐标线。"""
    plan = json.loads((data / "grid_plan.json").read_text(encoding="utf-8"))
    levels = [plan["axes"][name] for name in AXES]
    base = tuple(plan["base"][name] for name in AXES)
    zero_proxy = min(x for x in levels[2] if x > 0) / 10
    points = list(product(*levels))
    group = defaultdict(list)
    origin = defaultdict(set)
    for x in rows(data / "grid_folds.csv"):
        d, r = x["dataset"], x["missing_rate"]
        i = check_fold(x, masks)
        point = tuple(float(x[a]) for a in AXES)
        require(float(x["gamma"]) == plan["base"]["gamma"], "Gamma differs")
        device = "cpu" if (d in ("BBC", "3source") and r == "0.7") else "cuda:0"
        require(x["device"] == device, f"Unexpected device: {d} {r}")
        origin[d, r].add((x["device"], x["study"]))
        group[d, r, point].append((i, x))
    require(len(points) == 392 and set(group) == set(product(SETS, GRID_RATES, points)),
            "Incomplete joint grid")
    all_cells, winners, lines = [], [], []
    curves = {}
    for d, r in product(SETS, GRID_RATES):
        require(len(origin[d, r]) == 1, f"Mixed grid sources: {d} {r}")
        cells = {}
        for point in points:
            key = d, r, point
            fits = sorted(group[key], key=lambda item: item[0])
            scores = five_scores(fits, key)
            # 同一条件的样本数固定，总正确数可以避免浮点并列误差。
            counts = [int(x["n_samples"]) * float(x["acc"]) for _, x in fits]
            require(all(abs(v-round(v)) < 1e-7 for v in counts), f"ACC is inconsistent: {key}")
            cells[point] = dict(dataset=d, missing_rate=r, **dict(zip(AXES, point)),
                                gamma=plan["base"]["gamma"], masks=len(fits),
                                total_correct=sum(round(v) for v in counts), **scores)
        all_cells.extend(cells.values())
        peak = joint_peak(cells, base, zero_proxy)
        maximum = cells[peak]["total_correct"]
        winners.append(cells[peak])
        for i, name in enumerate(AXES):
            y = []
            for value in levels[i]:
                point = peak[:i] + (value,) + peak[i+1:]
                cell = cells[point]
                y.append(cell["acc_mean_pct"])
                lines.append(dict(selected=int(point == peak), curve="fixed_others",
                                  varied_coefficient=name, coefficient_value=value,
                                  joint_maximum_attained=(cell["total_correct"] == maximum), **cell))
            curves[d, r, name] = (levels[i], y, levels[i].index(peak[i]))
    require(len(lines) == 264 and sum(z["selected"] for z in lines) == 36, "Incomplete curves")
    write(out / "grid_cells.csv", all_cells)
    write(out / "best.csv", winners)
    write(out / "lines.csv", lines)
    return curves


def runtime(data, out, masks):
    """图 4。单次墙钟时间。失败或不适用不赋值，不能当零秒。"""
    records = {}
    for x in rows(data / "timings.csv"):
        key = x["dataset"], x["method"], x["missing_rate"]
        require(key not in records and check_fold(x, masks) == 0, f"Invalid timing key: {key}")
        if x["status"] == "success":
            t = float(x["wall_time_sec"])
            require(math.isfinite(t) and t > 0 and x["device"] == "cpu" and
                    x["cpu_threads"] == "2" and x["cpu_ids"] == "0|1", f"Invalid timing: {key}")
        else:
            require(x["wall_time_sec"] == "", f"Time assigned to an unavailable run: {key}")
        records[key] = x
    require(Counter(x["status"] for x in records.values()) ==
            {"success": 115, "failed": 5, "not_applicable": 36}, "Timing coverage differs")
    eligible = [d for d in sorted({key[0] for key in records})
                if all(records[d, m, r]["status"] == "success" for m, r in product(TIMED, RATES))]
    require(eligible == ["MNIST-4"], "Check timing coverage")
    selected = [records[eligible[0], m, r] for m, r in product(TIMED, RATES)]
    require(all(x["initialization_strategy"] == "shared_cluster" for x in selected
                if x["method"] == "IMVFC-SPL"), "Timing initialization changed")
    write(out / "bars.csv", selected)
    return {(x["method"], x["missing_rate"]): float(x["wall_time_sec"]) for x in selected}
