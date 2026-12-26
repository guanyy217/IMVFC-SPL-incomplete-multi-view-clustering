"""Rebuild the four IMVFC-SPL figures from the included numerical records."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


def choose_fonts(mode):
    import matplotlib as mpl
    from matplotlib import font_manager as fm

    if mode != "bundled":
        try:
            paths = []
            for style, weight in (("normal", "normal"), ("normal", "bold"),
                                  ("italic", "normal"), ("italic", "bold")):
                prop = fm.FontProperties(family="Times New Roman", style=style, weight=weight)
                path = fm.findfont(prop, fallback_to_default=False)
                if not fm.get_font(path).postscript_name.startswith("TimesNewRoman"):
                    raise ValueError("Times New Roman unavailable")
                paths.append(path)
            if len(set(paths)) == 4:
                return "Times New Roman", paths
        except (ValueError, OSError):
            pass
        if mode == "times":
            raise SystemExit("Times New Roman not found in all four styles. Use --font bundled.")
    fonts = Path(mpl.get_data_path()) / "fonts" / "ttf"
    return "STIXGeneral", [fonts / ("STIXGeneral" + s + ".ttf")
                           for s in ("", "Bol", "Italic", "BolIta")]


def build(out, args):
    import matplotlib as mpl
    mpl.use("Agg")
    mpl.rcdefaults()
    from derive import ranking, runtime, sensitivity, verify_inputs
    import charts
    import framework
    import pymupdf

    masks = verify_inputs(DATA)
    results = ranking(DATA, out, masks)
    curves = sensitivity(DATA, out, masks)
    bars = runtime(DATA, out, masks)
    family, paths = choose_fonts(args.font)
    config = {
        "font.family": family, "pdf.fonttype": 42, "text.usetex": False,
        "mathtext.fontset": "custom", "mathtext.rm": family,
        "mathtext.it": family + ":italic", "mathtext.bf": family + ":bold",
        "mathtext.fallback": None, "axes.unicode_minus": False,
    }

    # 原图保留 h_j。按需另存一张与期刊正文记号一致的候选图。
    stems = ["IMVFC_SPL_framework_architecture", "CD_fixed_52",
             "parameter_joint_acc_lines", "runtime_mnist4", "CD_print_2x2"]
    framework.draw(out / (stems[0] + ".pdf"), paths)
    if args.journal_symbol:
        stems.append("framework_pj")
        framework.draw(out / "framework_pj.pdf", paths, pool="p")
    with mpl.rc_context(config):
        charts.plot_ranks(out, *results)
        with mpl.rc_context({"font.size": 8.5}):
            charts.plot_grid(out, curves)
            with mpl.rc_context({"hatch.linewidth": .52}):
                charts.plot_timing(out, bars)

    # 所有 PNG 都从本次新绘制的单页矢量 PDF 渲染，绝不以原论文图作输入。
    info = {}
    for stem in stems:
        with pymupdf.open(out / (stem + ".pdf")) as doc:
            page = doc[0]
            drawings = page.get_drawings()
            if len(doc) != 1 or page.get_images(full=True) or not drawings:
                raise ValueError(f"Expected vector graphics in {stem}")
            page.get_pixmap(dpi=args.dpi, alpha=False).save(out / (stem + ".png"))
            info[stem] = dict(width_pt=round(page.rect.width, 2),
                              height_pt=round(page.rect.height, 2), paths=len(drawings))
    report = dict(font=family, dpi=args.dpi, nominal_cd=results[1], mean_ranks=results[0],
                  curves=len(curves), points=sum(len(row) for _, row, _ in curves.values()),
                  bars=len(bars), files=info)
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"OK | {family} | CD {results[1]:.6f} | {len(curves)} curves | {len(bars)} bars")
    print(f"{len(stems)} PDF/PNG pairs and derived CSVs in {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Output directory")
    parser.add_argument("--font", choices=["auto", "times", "bundled"], default="auto",
                        help="Use installed Times New Roman or Matplotlib's bundled STIXGeneral")
    parser.add_argument("--dpi", type=int, default=360, help="PNG resolution, default 360")
    parser.add_argument("--journal-symbol", action="store_true",
                        help="Also draw framework_pj with the notation of the journal text")
    args = parser.parse_args()
    out = args.out.expanduser().resolve()
    if out == HERE or out.is_relative_to(DATA) or not 72 <= args.dpi <= 1200:
        parser.error("Choose a separate output directory and 72–1200 dpi")
    out.mkdir(parents=True, exist_ok=True)

    # Font and graphics caches are confined to the output directory and removed on exit.
    with tempfile.TemporaryDirectory(prefix=".plot-", dir=out) as tmp:
        for key in ("MPLCONFIGDIR", "XDG_CACHE_HOME", "TMPDIR", "TEMP", "TMP"):
            os.environ[key] = tmp
        tempfile.tempdir = tmp
        build(out, args)


if __name__ == "__main__":
    main()
