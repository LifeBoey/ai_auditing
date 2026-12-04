"""
How well every translation-audit method finds planted errors: precision-recall
curves, precision/recall/F1 across thresholds, and recall per error type.

Inputs:
    ground-truth CSV       references with planted errors (make_planted_translation_errors.py)
    translation CSVs       file_name,language,translation (one per model, from translate.py)
    planted-error key      file_name,error_type,... (from make_planted_translation_errors.py)

Every reference is scored exactly as detect_translation_errors.py does. The
methods are on different scales (a chrF gap, a TER, a percentile rank), so:

    <prefix>_pr.png           one panel per method: its precision-recall curve over
                              the whole ranking (no threshold needed), with the other
                              methods in gray behind it, the default threshold
                              marked, and average precision (AP) and P@K above
    <prefix>_thresholds.png   one panel per method: precision, recall and F1 against
                              the threshold, over that method's own range
                              (THRESHOLD_RANGES), default and best-F1 thresholds marked
    <prefix>_error_types.png  recall of each error type in each method's top K rows
                              (K = number of planted errors): which methods catch the
                              subtle errors
    <prefix>_points.csv       every threshold point (method, threshold, flagged, tp,
                              precision, recall, f1)
    <prefix>_summary.csv      per method: AP, P@K, default and best-F1 threshold with
                              their precision/recall/F1, and recall@K per error type

A summary table is also printed.
"""

import csv
import math
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from detect_translation_errors import (
    METHODS, BASE_METHODS, DEFAULT_ENSEMBLE_OF, NORMALIZERS, average_precision, ranked,
    read_key, resolve_thresholds, score_all,
)

# Threshold sweep range of every method (21 evenly spaced points, plus its default)
THRESHOLD_RANGES = {
    "chrf_mean": (0, 1), "chrf_best": (0, 1), "chrf_relative": (-0.2, 0.8),
    "bleu_multi": (0, 1), "ter_min": (0, 1.5), "content_error_rate": (0, 1),
    "content_relative": (-2, 8), "length_deviation": (0, 1.5), "rank_mean": (0, 1), "rrf": (0, 1), "vote": (0, 1),
}

# Chart colors (reference palette, light mode)
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"
CONTEXT = "#d6d5ce"   # other methods behind the highlighted one
HIGHLIGHT = "#2a78d6"  # categorical slot 1
SERIES = [  # (key, label, color, marker)
    ("precision", "Precision", "#2a78d6", "o"),
    ("recall", "Recall", "#eb6834", "s"),
    ("f1", "F1", "#1baf7a", "^"),
]
# Sequential blue ramp, steps 100 -> 650, for recall 0 -> 1
RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#104281"]


def thresholds_for(method, default):
    lo, hi = THRESHOLD_RANGES[method]
    grid = {round(lo + (hi - lo) * i / 20, 4) for i in range(21)} | {default}
    return sorted(grid)


def sweep(rows, method, planted, thresholds):
    """Precision/recall/F1 of flagging method >= t at every threshold t."""
    k = len(planted)
    points = []
    for t in thresholds:
        flagged = {r["file_name"] for r in rows if r[method] >= t}
        tp = len(flagged & planted)
        precision = tp / len(flagged) if flagged else math.nan
        recall = tp / max(k, 1)
        f1 = 2 * precision * recall / (precision + recall) if tp else 0.0
        points.append({"method": method, "threshold": t, "flagged": len(flagged), "tp": tp,
                       "precision": precision, "recall": recall, "f1": f1})
    return points


def pr_curve(rows, method, planted):
    """(recalls, precisions) at every distinct score cut-off, highest score first."""
    order = ranked(rows, method)
    recalls, precisions, tp = [], [], 0
    for i, r in enumerate(order):
        tp += r["file_name"] in planted
        if i + 1 == len(order) or order[i + 1][method] != r[method]:
            recalls.append(tp / len(planted))
            precisions.append(tp / (i + 1))
    return recalls, precisions


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BASELINE)


def panel_grid(n, n_cols=5, width=3.3, height=3.3):
    n_rows = -(-n // n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(width * n_cols, height * n_rows + 0.6),
                             sharey=True, facecolor=SURFACE)
    axes = axes.ravel()
    for ax in axes[n:]:
        ax.set_visible(False)
    return fig, axes


def draw_pr(results, title, output_png):
    order = sorted(results, key=lambda m: -results[m]["ap"])
    fig, axes = panel_grid(len(order))
    for ax, method in zip(axes, order):
        style_axes(ax)
        for other in order:
            if other != method:
                ax.plot(*results[other]["pr"], color=CONTEXT, linewidth=1,
                        drawstyle="steps-post", zorder=2)
        ax.plot(*results[method]["pr"], color=HIGHLIGHT, linewidth=2, drawstyle="steps-post",
                zorder=3)
        d = results[method]["default"]
        if not math.isnan(d["precision"]):
            ax.plot(d["recall"], d["precision"], marker="o", markersize=9, markerfacecolor="none",
                    markeredgecolor=INK, markeredgewidth=1.5, zorder=4)
        info = results[method]
        ax.set_title(method, loc="left", fontsize=10, color=INK, pad=20)
        ax.text(0, 1.02, f"AP {info['ap']:.2f}   P@K {info['p_at_k']:.2f}", transform=ax.transAxes,
                fontsize=8, color=INK_SECONDARY, ha="left", va="bottom")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.03, 1.05)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xlabel("recall", color=INK_SECONDARY, fontsize=8.5)
    for ax in axes[::5]:
        ax.set_ylabel("precision", color=INK_SECONDARY, fontsize=8.5)

    handles = [Line2D([], [], color=HIGHLIGHT, linewidth=2, label="this method"),
               Line2D([], [], color=CONTEXT, linewidth=1, label="other methods"),
               Line2D([], [], color="none", marker="o", markersize=8, markerfacecolor="none",
                      markeredgecolor=INK, label="default threshold")]
    finish(fig, title + " — panels ordered by AP", handles, output_png)


def draw_thresholds(results, title, output_png):
    fig, axes = panel_grid(len(results), width=3.4, height=3.5)
    for ax, (method, info) in zip(axes, results.items()):
        style_axes(ax)
        points = info["points"]
        xs = [p["threshold"] for p in points]
        ax.axvline(info["default_threshold"], color=MUTED, linewidth=1, linestyle=(0, (4, 3)),
                   zorder=1)
        for key, _, color, marker in SERIES:
            ax.plot(xs, [p[key] for p in points], color=color, linewidth=2, marker=marker,
                    markersize=4, markeredgecolor=SURFACE, markeredgewidth=1, zorder=3)
        best = info["best"]
        ax.plot(best["threshold"], best["f1"], marker="o", markersize=10, markerfacecolor="none",
                markeredgecolor=INK, markeredgewidth=1.5, zorder=4)
        d = info["default"]
        ax.text(0, 1.03,
                f"default ≥{info['default_threshold']:g}: P {d['precision']:.2f} "
                f"R {d['recall']:.2f} F1 {d['f1']:.2f}\n"
                f"best F1 ≥{best['threshold']:g}: P {best['precision']:.2f} "
                f"R {best['recall']:.2f} F1 {best['f1']:.2f}",
                transform=ax.transAxes, fontsize=7, color=INK_SECONDARY, ha="left",
                va="bottom", linespacing=1.5)
        ax.set_title(method, loc="left", fontsize=10, color=INK, pad=30)
        ax.set_ylim(-0.03, 1.05)
        ax.set_xlabel("threshold (flag if ≥)", color=INK_SECONDARY, fontsize=8.5)

    handles = [Line2D([], [], color=color, linewidth=2, marker=marker, markersize=5,
                      markeredgecolor=SURFACE, label=label) for _, label, color, marker in SERIES]
    handles += [Line2D([], [], color="none", marker="o", markersize=8, markerfacecolor="none",
                       markeredgecolor=INK, label="best F1"),
                Line2D([], [], color=MUTED, linewidth=1, linestyle=(0, (4, 3)),
                       label="default threshold")]
    finish(fig, title, handles, output_png)


def draw_error_types(results, error_types, type_counts, title, output_png):
    methods = sorted(results, key=lambda m: -results[m]["ap"])
    fig, ax = plt.subplots(figsize=(1.0 * len(error_types) + 2.6, 0.42 * len(methods) + 1.6),
                           facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    cmap = LinearSegmentedColormap.from_list("ramp", RAMP)
    grid = [[results[m]["recall_at_k"][t] for t in error_types] for m in methods]
    ax.imshow(grid, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i, m in enumerate(methods):
        for j, t in enumerate(error_types):
            value = grid[i][j]
            caught = round(value * type_counts[t])
            ax.text(j, i, f"{caught}/{type_counts[t]}", ha="center", va="center", fontsize=8.5,
                    color="#ffffff" if value >= 0.55 else INK)
    ax.set_xticks(range(len(error_types)), error_types, rotation=30, ha="right", fontsize=8.5,
                  color=INK_SECONDARY)
    ax.set_yticks(range(len(methods)), methods, fontsize=8.5, color=INK_SECONDARY)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    # 2px surface gaps between cells
    ax.set_xticks([x - 0.5 for x in range(1, len(error_types))], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(methods))], minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=10)
    fig.tight_layout()
    fig.savefig(output_png, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def finish(fig, title, handles, output_png):
    fig.suptitle(title, x=0.01, y=0.995, ha="left", va="top", fontsize=12, color=INK)
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.005, 0.965),
               ncol=len(handles), frameon=False, fontsize=9, labelcolor=INK_SECONDARY,
               handlelength=2.2)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(output_png, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def draw_translation_precision_recall(ground_truth_csv, translation_csvs, planted_key_csv,
                                      output_prefix, normalizer="whisper",
                                      reference_column="english_reference",
                                      ensemble_of=DEFAULT_ENSEMBLE_OF, per_language=False,
                                      title=None):
    """
    Score the references, evaluate every method against the planted key and
    write the charts and CSVs described above, named <output_prefix>_*.

    Returns:
        dict: method -> {"ap", "p_at_k", "pr", "points", "best", "default",
                         "default_threshold", "recall_at_k"}
    """
    rows, _ = score_all(ground_truth_csv, translation_csvs, normalizer, reference_column,
                        ensemble_of, per_language)
    key = read_key(planted_key_csv)
    planted = set(key) & {r["file_name"] for r in rows}
    if not planted:
        raise ValueError("No planted file in the key was scored; check the inputs match.")
    k = len(planted)
    error_types = sorted({key[f] for f in planted})
    type_counts = {t: sum(key[f] == t for f in planted) for t in error_types}
    thresholds = resolve_thresholds()

    results = {}
    for method in METHODS:
        top_k = {r["file_name"] for r in ranked(rows, method)[:k]}
        points = sweep(rows, method, planted, thresholds_for(method, thresholds[method]))
        results[method] = {
            "ap": average_precision(rows, method, planted),
            "p_at_k": len(top_k & planted) / k,
            "pr": pr_curve(rows, method, planted),
            "points": points,
            # Ties go to the lower threshold (listed first)
            "best": max(points, key=lambda p: p["f1"]),
            "default": next(p for p in points if p["threshold"] == thresholds[method]),
            "default_threshold": thresholds[method],
            "recall_at_k": {t: len({f for f in top_k & planted if key[f] == t}) / type_counts[t]
                            for t in error_types},
        }

    output_prefix = Path(output_prefix)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    out = {name: f"{output_prefix}_{name}" for name in
           ("pr.png", "thresholds.png", "error_types.png", "points.csv", "summary.csv")}

    run = title or Path(ground_truth_csv).stem
    subtitle = f"{run} ({len(rows)} utterances, {k} planted errors, {len(translation_csvs)} models)"
    draw_pr(results, f"Precision-recall by method: {subtitle}", out["pr.png"])
    draw_thresholds(results, f"Precision, recall and F1 by threshold: {subtitle}",
                    out["thresholds.png"])
    draw_error_types(results, error_types, type_counts,
                     f"Planted errors caught in each method's top {k}: {run}",
                     out["error_types.png"])

    with open(out["points.csv"], "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(results[METHODS[0]]["points"][0]))
        writer.writeheader()
        for info in results.values():
            writer.writerows({**p, "precision": "" if math.isnan(p["precision"])
                              else p["precision"]} for p in info["points"])

    summary = []
    for method, info in results.items():
        d, b = info["default"], info["best"]
        summary.append({
            "method": method, "ensembled": method in ensemble_of,
            "ap": info["ap"], "p_at_k": info["p_at_k"],
            "default_threshold": info["default_threshold"], "default_precision": d["precision"],
            "default_recall": d["recall"], "default_f1": d["f1"],
            "best_f1_threshold": b["threshold"], "best_precision": b["precision"],
            "best_recall": b["recall"], "best_f1": b["f1"],
            **{f"recall_at_k_{t}": v for t, v in info["recall_at_k"].items()},
        })
    with open(out["summary.csv"], "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows({kk: "" if isinstance(v, float) and math.isnan(v) else v
                          for kk, v in s.items()} for s in summary)

    print(f"Scored {len(rows)} utterances, {k} planted errors, "
          f"{len(translation_csvs)} models.\n")
    print(f"{'method':<20}{'AP':>6}{'P@K':>6}{'default':>9}{'prec':>6}{'recall':>7}{'F1':>6}"
          f"   {'best-F1':>8}{'prec':>6}{'recall':>7}{'F1':>6}")
    for s in sorted(summary, key=lambda s: -s["ap"]):
        print(f"{s['method']:<20}{s['ap']:>6.2f}{s['p_at_k']:>6.2f}"
              f"{s['default_threshold']:>9g}{s['default_precision']:>6.2f}"
              f"{s['default_recall']:>7.2f}{s['default_f1']:>6.2f}   "
              f"{s['best_f1_threshold']:>8g}{s['best_precision']:>6.2f}"
              f"{s['best_recall']:>7.2f}{s['best_f1']:>6.2f}")
    print("\nWrote " + ", ".join(out.values()))
    return results


def parse_args():
    parser = argparse.ArgumentParser(
        description="Draw precision-recall curves, threshold sweeps and per-error-type "
                    "recall of every translation-audit method against a planted-error key."
    )
    parser.add_argument("--ground-truth-csv", required=True)
    parser.add_argument("--translations", nargs="+", required=True,
                        help="One translation CSV per model (from translate.py).")
    parser.add_argument("--planted-key", required=True,
                        help="Answer key from make_planted_translation_errors.py.")
    parser.add_argument("--output-prefix", default="precision_recall_curves/translation",
                        help="Outputs are <prefix>_pr.png, _thresholds.png, _error_types.png, "
                             "_points.csv and _summary.csv.")
    parser.add_argument("--reference-column", default="english_reference")
    parser.add_argument("--ensemble-of", nargs="+", default=DEFAULT_ENSEMBLE_OF,
                        choices=BASE_METHODS)
    parser.add_argument("--per-language", action="store_true",
                        help="Ensembles rank rows within their language.")
    parser.add_argument("--normalizer", default="whisper", choices=sorted(NORMALIZERS))
    parser.add_argument("--title", default=None,
                        help="Name of the run shown on the charts (default: the ground-truth "
                             "file name).")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    draw_translation_precision_recall(
        ground_truth_csv=args.ground_truth_csv,
        translation_csvs=args.translations,
        planted_key_csv=args.planted_key,
        output_prefix=args.output_prefix,
        normalizer=args.normalizer,
        reference_column=args.reference_column,
        ensemble_of=args.ensemble_of,
        per_language=args.per_language,
        title=args.title,
    )
