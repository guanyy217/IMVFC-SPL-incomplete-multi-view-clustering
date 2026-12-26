"""图 2、3、4 的绘图部分。统计规则见 derive.py。"""
import math
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
import numpy as np

from derive import AXES, GRID_RATES, METRICS, RATES, SETS, TIMED

OWN = "IMVFC-SPL"
INK, GRAY = "#222629", "#62686A"
BLUE, GOLD, GREEN, RED = ("xkcd:cobalt blue", "xkcd:golden yellow",
                          "xkcd:emerald green", "xkcd:vermillion")
TITLE = ("Membership agreement", "Feature reconstruction", "Geometric alignment")
STYLES = {
    "NGs": (BLUE, "o", "-"),
    "BDGP": ("xkcd:dark gold", "D", (0, (4, 1.2))),
    "BBC": (GREEN, "^", (0, (3, 1, 1, 1))),
    "3source": (RED, "s", (0, (1.5, 1))),
}


def save(fig, path, title):
    fig.savefig(path, metadata={"Title": title, "CreationDate": None, "ModDate": None})
    plt.close(fig)


def rank_panel(ax, letter, ranks, cd, groups):
    ax.set(xlim=(0, 120), ylim=(0, 71))
    ax.set_axis_off()

    def rank_x(rank):
        return 44.5 + (rank - 1) * 5.35

    bracket_left, bracket_right = rank_x(7 - cd), rank_x(7)
    ax.plot([bracket_left, bracket_left, bracket_right, bracket_right], [60, 63, 63, 60], color=INK, lw=.52)
    ax.text((bracket_left + bracket_right) / 2, 64.2, f"CD = {cd:.2f}",
            ha="center", va="bottom", fontsize=6.55, color=INK)
    ax.plot([rank_x(1), rank_x(7)], [51, 51], color=INK, lw=.55)
    for rank in range(1, 8):
        x = rank_x(rank)
        ax.plot([x, x], [51, 53], color=INK, lw=.45)
        ax.text(x, 54, str(rank), ha="center", va="bottom", fontsize=6.65, color=INK)

    ordered = sorted(ranks, key=lambda method: (ranks[method], method))
    for group, anchor, is_left in ((ordered[:4], 43, True), (reversed(ordered[4:]), 74.1, False)):
        for index, method in enumerate(group):
            y = 31.5 - index * 7.85
            x = rank_x(ranks[method])
            ax.plot([x, x, anchor], [51, y, y], color=BLUE if method == OWN else GRAY,
                    lw=.61 if method == OWN else .43)
            rank_label = f"{ranks[method]:.2f}"
            style = {"va": "center", "fontsize": 6.2, "color": INK,
                     "fontweight": "bold" if method == OWN else "normal"}
            if is_left:
                ax.text(anchor - 13.9, y, method, ha="right", **style)
                ax.text(anchor - 1.15, y, rank_label, ha="right", **style)
            else:
                ax.text(anchor + 12, y, rank_label, ha="right", **style)
                ax.text(anchor + 13.9, y, method, ha="left", **style)
    # 横线连接组内最大名次差小于 CD 的极大连续区间。
    for i, names in enumerate(groups):
        left = rank_x(ranks[names[0]]) - .45
        right = rank_x(ranks[names[-1]]) + .45
        y = 46.5 - i * 3.6
        ax.plot([left, right], [y, y], color=INK, lw=1.42, solid_capstyle="butt")
    ax.text(60, 3.6, f"({letter})", ha="center", va="center", fontsize=7.7, color=INK)


def plot_ranks(out, panels, cd, groups):
    """保留原始四联图，同时给出两行两列的独立阅读版。"""
    fig, axes = plt.subplots(1, 4, figsize=(7.14, 1.075))
    fig.subplots_adjust(left=.013, right=.991, top=.992, bottom=.008, wspace=.068)
    for ax, metric, letter in zip(axes, METRICS, "abcd"):
        rank_panel(ax, letter, panels[metric], cd, groups[metric])

    # TeX 中分别从 x=0 和 x=255.45 bp 开始，各取宽 255.45 bp。
    # 直接用轴的位置重绘各子图，行间空 3 bp。
    width, height, gap = 255.45, 77.4, 3
    total = 2 * height + gap
    pair = plt.figure(figsize=(width / 72, total / 72))
    for i, (ax, metric, letter) in enumerate(zip(axes, METRICS, "abcd")):
        x, y, w, h = ax.get_position().bounds
        x = (x * 514.08 - (i // 2) * width) / width
        y = (y * height + (1 - i // 2) * (height + gap)) / total
        target = pair.add_axes([x, y, w * 514.08 / width, h * height / total])
        rank_panel(target, letter, panels[metric], cd, groups[metric])
    save(fig, out / "CD_fixed_52.pdf", "Critical differences across four metrics")
    save(pair, out / "CD_print_2x2.pdf", "Mean ranks, print arrangement")


def ticks(x):
    if x == 0 or .1 <= x <= 10:
        return f'{x:g}'
    return r'$10^{' + str(round(math.log10(x))) + '}$'


def plot_grid(out, curves):
    """3 列是缺失率，3 行是逐一改变的系数，实心符号只标所选联合峰。"""
    fw, fh = 3.48, 3.45
    fig, axs = plt.subplots(3, 3, figsize=(fw, fh), sharey="row")
    fig.subplots_adjust(left=.126, right=.986, bottom=.132, top=.853, hspace=.685, wspace=.144)
    sz = 7.55
    for j, rate in enumerate(GRID_RATES):
        rect = axs[0, j].get_position()
        fig.text((rect.x0 + rect.x1)/2, .992, f"{int(100*float(rate))}% incomplete",
                 ha="center", va="top", weight="bold", fontsize=sz + .5)
    for i, axis in enumerate(AXES):
        vals = [v for (_, _, a), (_, row, _) in curves.items() if a == axis for v in row]
        low = math.floor(min(vals) / 10) * 10
        high = math.ceil(max(vals) / 10) * 10
        step = 10 if high - low <= 30 else 20
        yt = list(range(low, high + 1, step))
        if len(yt) > 5:
            yt = list(range(low, high + 1, 30))
        pad = max(1., (high-low) * .06)
        pos = axs[i, 0].get_position()
        fig.text(pos.x0, pos.y1 + .016, r"$\lambda_{" + axis[-1] + "}$  " + TITLE[i],
                 fontsize=sz + .68, weight="bold", va="bottom")
        for j, rate in enumerate(GRID_RATES):
            ax = axs[i, j]
            for d in SETS:
                levels, y, t = curves[d, rate, axis]
                color, marker, style = STYLES[d]
                idx = np.arange(len(y))
                ax.plot(idx, y, color=color, marker=marker, linestyle=style, lw=1.0,
                        ms=2.85, mfc="white", mew=.77)
                ax.plot(t, y[t], marker=marker, mfc=color, mec="white", mew=.40,
                        ms=4.75, linestyle="none", zorder=5)
            labels = [ticks(x) if x in (0, .001, .1, 10, 1000) else "" for x in levels]
            ax.set_xticks(idx, labels)
            if levels[0] == 0:
                ax.get_xticklabels()[0].set_ha("right")
            ax.set_yticks(yt)
            ax.set(xlim=(-.53, len(idx)-.47), ylim=(low-pad, high+pad))
            ax.tick_params(length=1.95, pad=1.38, width=.5, labelsize=sz-.48)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["bottom", "left"]].set_linewidth(.55)
            ax.grid(axis="y", color="#d4d4d4", lw=.4)
            ax.set_axisbelow(True)
    fig.supylabel("Mean ACC (%)", fontsize=sz+.48, x=.003)
    keys = []
    for d in SETS:
        color, marker, style = STYLES[d]
        keys.append(Line2D([], [], label=d, color=color, marker=marker, linestyle=style, lw=1,
                           ms=3.25, mfc="white", mew=.87))
    fig.legend(handles=keys, ncol=4, loc="lower center", bbox_to_anchor=(.527,.004),
               frameon=False, fontsize=sz+.28, handlelength=1.9, handletextpad=.38,
               columnspacing=1.32)
    save(fig, out / "parameter_joint_acc_lines.pdf", "Coefficient sensitivity before reciprocal transfer")


def plot_timing(out, timings):
    """柱底为 1 秒，对数坐标的柱顶为单次实测秒数。"""
    fig, ax = plt.subplots(figsize=(3.48, 1.92))
    fig.subplots_adjust(left=.183, right=.995, bottom=.225, top=.765)
    x = np.arange(4)
    fills = (BLUE, GOLD, GREEN, RED)
    hatches = ("", "///", r"\\", "..")
    for i, (method, fill, hatch) in enumerate(zip(TIMED, fills, hatches, strict=True)):
        seconds = np.array([timings[method, r] for r in RATES])
        bars = ax.bar(x + (i-1.5)*.207, seconds-1, width=.19, bottom=1,
                      edgecolor="#161616", lw=.48, label=method.replace("_", "-"),
                      color=fill, hatch=hatch)
        heights = [bar.get_y() + bar.get_height() for bar in bars]
        if not np.allclose(heights, seconds, rtol=1e-12):
            raise ValueError(f"Check heights for {method}")
    ax.set(yscale="log", ylim=(1, 23500), xlim=(-.515, 3.515))
    ax.set_xticks(x, ["10%", "30%", "50%", "70%"])
    ax.set_yticks([1, 10, 100, 1000, 10000], ["1", "10", "100", "1,000", "10,000"])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Incomplete objects", labelpad=1.4, fontsize=8.5)
    ax.set_ylabel("Wall time (s, log scale)", labelpad=1.8, fontsize=8.15)
    ax.tick_params(length=2.4, labelsize=7.9, pad=2.1, width=.55)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_linewidth(.55)
    ax.grid(axis="y", lw=.42, color="#c9c9c9")
    ax.set_axisbelow(True)
    handles, labels = ax.get_legend_handles_labels()
    order = [0, 2, 1, 3]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], ncol=2,
               loc="upper center", bbox_to_anchor=(.547, 1.01), fontsize=8.45,
               columnspacing=1.9, labelspacing=.25, frameon=False, handlelength=1.7,
               handleheight=.94, handletextpad=.5, borderaxespad=.1)
    save(fig, out / "runtime_mnist4.pdf", "Single-fold CPU runtime on MNIST-4")
