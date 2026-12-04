"""
Precision, recall and F1 of every label-error metric across a range of
thresholds, measured against planted errors.

Inputs:
    ground-truth CSV       file_name,annotation   (annotations with planted errors)
    transcript CSVs        file_name,annotation   (one per model, from transcribe.py)
    planted-error key      file_name,error_type,... (from make_planted_errors.py)

Every utterance is scored exactly as detect_label_errors.py does. Then, for each
metric in METRICS, the flagging rule (flagged = metric >= threshold) is applied
at every threshold in THRESHOLDS (0.00 to 1.00 in steps of 0.05; every metric
is a rate), and precision, recall and F1 against the planted key are recorded.
At >= 0 every row is flagged. When a threshold flags nothing, precision is
undefined and left blank.

Outputs:
    a PNG with one panel per metric: precision, recall and F1 against the
        threshold, with the default threshold and the best-F1 threshold marked
    a CSV of every point (metric, threshold, flagged, tp, precision, recall, f1)
    a summary table printed to stdout
"""

import csv
import math
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from detect_label_errors import (
    METRICS, NORMALIZER_CHOICES, default_threshold, make_normalizer, read_annotations, score_utterance,
)

THRESHOLDS = [round(0.05 * i, 2) for i in range(21)]

# Chart colors (reference palette, light mode)
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"
SERIES = [  # (key, label, color, marker)
    ("precision", "Precision", "#2a78d6", "o"),
    ("recall", "Recall", "#eb6834", "s"),
    ("f1", "F1", "#1baf7a", "^"),
]


def score_all(ground_truth_csv, transcript_csvs, normalizer="auto", language="en"):
    """Score every annotation like detect_label_errors, without writing or flagging."""
    normalizer = make_normalizer(normalizer, language)

    ground_truth = read_annotations(ground_truth_csv)
    models = {Path(p).stem: read_annotations(p) for p in transcript_csvs}
    if len(models) != len(transcript_csvs):
        raise ValueError("Transcript CSVs must have distinct file names (model names).")

    rows = []
    for file_name, annotation in ground_truth.items():
        model_texts = {
            name: normalizer(texts[file_name])
            for name, texts in models.items() if file_name in texts
        }
        if model_texts:
            row = {"file_name": file_name}
            row.update(score_utterance(normalizer(annotation), model_texts))
            rows.append(row)
    return rows


def sweep(rows, metric, planted):
    """Precision/recall/F1 of flagging metric >= t at every threshold t of the metric."""
    k = len(planted)
    points = []
    for t in THRESHOLDS:
        flagged = {r["file_name"] for r in rows if r[metric] >= t}
        tp = len(flagged & planted)
        precision = tp / len(flagged) if flagged else math.nan
        recall = tp / max(k, 1)
        f1 = 2 * precision * recall / (precision + recall) if tp else 0.0
        points.append({"metric": metric, "threshold": t, "flagged": len(flagged), "tp": tp,
                       "precision": precision, "recall": recall, "f1": f1})
    return points


def draw(curves, title, output_png):
    """One panel per metric: precision, recall and F1 against the threshold."""
    n_cols = 3
    n_rows = -(-len(curves) // n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.2 * n_cols, 4.0 * n_rows),
                             sharey=True, facecolor=SURFACE)
    axes = axes.ravel()

    for ax, (metric, info) in zip(axes, curves.items()):
        ax.set_facecolor(SURFACE)
        points = info["points"]
        xs = [p["threshold"] for p in points]

        default_t = info["default_threshold"]
        ax.axvline(default_t, color=MUTED, linewidth=1, linestyle=(0, (4, 3)), zorder=1)

        for key, _, color, marker in SERIES:
            ax.plot(xs, [p[key] for p in points], color=color, linewidth=2, marker=marker,
                    markersize=4.5, markeredgecolor=SURFACE, markeredgewidth=1, zorder=3)

        best = info["best"]
        ax.plot(best["threshold"], best["f1"], marker="o", markersize=11,
                markerfacecolor="none", markeredgecolor=INK, markeredgewidth=1.5, zorder=4)

        # Stats sit between the title and the plot, so they never cover a curve
        d = info["default"]
        ax.text(0, 1.03,
                f"default ≥{default_t:.2f}:  P {d['precision']:.2f}  "
                f"R {d['recall']:.2f}  F1 {d['f1']:.2f}\n"
                f"best F1 ≥{best['threshold']:.2f}:  "
                f"P {best['precision']:.2f}  R {best['recall']:.2f}  F1 {best['f1']:.2f}",
                transform=ax.transAxes, fontsize=7.5, color=INK_SECONDARY, ha="left",
                va="bottom", linespacing=1.5)

        ax.set_title(metric, loc="left", fontsize=10.5, color=INK, pad=34)
        ax.set_ylim(-0.03, 1.05)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xlabel("threshold (flag if rate ≥)", color=INK_SECONDARY, fontsize=8.5)
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, labelsize=8, length=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(BASELINE)

    for ax in axes[len(curves):]:
        ax.set_visible(False)

    handles = [Line2D([], [], color=color, linewidth=2, marker=marker, markersize=5,
                      markeredgecolor=SURFACE, label=label)
               for _, label, color, marker in SERIES]
    handles.append(Line2D([], [], color="none", marker="o", markersize=9,
                          markerfacecolor="none", markeredgecolor=INK, label="best F1"))
    handles.append(Line2D([], [], color=MUTED, linewidth=1, linestyle=(0, (4, 3)),
                          label="default threshold"))
    fig.suptitle(title, x=0.01, y=0.99, ha="left", va="top", fontsize=12, color=INK)
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.005, 0.955), ncol=5,
               frameon=False, fontsize=9, labelcolor=INK_SECONDARY, handlelength=2.2)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(output_png, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def draw_precision_recall_curves(ground_truth_csv, transcript_csvs, planted_key_csv,
                                 output_png, output_csv, normalizer="auto", title=None,
                                 language="en"):
    """
    Score the annotations, sweep every metric over its threshold range against
    the planted key, and write the curves to output_png and output_csv. `title`
    names the run on the chart (default: the ground-truth file name).

    Returns:
        dict: metric -> {"points", "best", "default", "default_threshold"}
    """
    rows = score_all(ground_truth_csv, transcript_csvs, normalizer, language)
    with open(planted_key_csv, newline="", encoding="utf-8") as fh:
        key = {r["file_name"] for r in csv.DictReader(fh)}
    planted = key & {r["file_name"] for r in rows}
    if not planted:
        raise ValueError("No planted file in the key was scored; check the inputs match.")

    curves = {}
    for metric in METRICS:
        points = sweep(rows, metric, planted)
        threshold = default_threshold(metric)
        curves[metric] = {
            "points": points,
            # Ties go to the lower threshold (listed first)
            "best": max(points, key=lambda p: p["f1"]),
            "default": next(p for p in points if p["threshold"] == threshold),
            "default_threshold": threshold,
        }

    with open(output_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(curves[METRICS[0]]["points"][0]))
        writer.writeheader()
        for info in curves.values():
            writer.writerows({**p, "precision": "" if math.isnan(p["precision"])
                              else p["precision"]} for p in info["points"])

    chart_title = (f"Precision, recall and F1 by threshold: "
                   f"{title or Path(ground_truth_csv).stem} "
                   f"({len(rows)} utterances, {len(planted)} planted errors)")
    draw(curves, chart_title, output_png)

    print(f"Scored {len(rows)} utterances, {len(planted)} planted errors, "
          f"{len(transcript_csvs)} models.\n")
    print(f"{'metric':<20}{'default':>8}{'prec':>6}{'recall':>7}{'F1':>6}"
          f"   {'best-F1':>8}{'prec':>6}{'recall':>7}{'F1':>6}")
    for metric, info in curves.items():
        d, b = info["default"], info["best"]
        print(f"{metric:<20}{info['default_threshold']:>8.2f}"
              f"{d['precision']:>6.2f}{d['recall']:>7.2f}{d['f1']:>6.2f}   "
              f"{b['threshold']:>8.2f}{b['precision']:>6.2f}"
              f"{b['recall']:>7.2f}{b['f1']:>6.2f}")
    print(f"\nWrote {output_png} and {output_csv}")
    return curves


def parse_args():
    parser = argparse.ArgumentParser(
        description="Draw precision, recall and F1 of every label-error metric across "
                    "a range of thresholds, against a planted-error key."
    )
    parser.add_argument("--ground-truth-csv", required=True)
    parser.add_argument("--transcripts", nargs="+", required=True,
                        help="One transcript CSV per model (from transcribe.py).")
    parser.add_argument("--planted-key", required=True,
                        help="planted_errors_key.csv from make_planted_errors.py.")
    parser.add_argument("--output-png", default="precision_recall_curves.png")
    parser.add_argument("--output-csv", default="precision_recall_points.csv")
    parser.add_argument("--normalizer", default="auto", choices=NORMALIZER_CHOICES,
                        help="Text normalization before scoring (default: auto = whisper for "
                             "English, unicode for other languages).")
    parser.add_argument("--language", default="en",
                        help="Language of the audio, e.g. en or zh; empty if unknown.")
    parser.add_argument("--title", default=None,
                        help="Name of the run shown on the chart (default: the "
                             "ground-truth file name).")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    draw_precision_recall_curves(
        ground_truth_csv=args.ground_truth_csv,
        transcript_csvs=args.transcripts,
        planted_key_csv=args.planted_key,
        output_png=args.output_png,
        output_csv=args.output_csv,
        normalizer=args.normalizer,
        language=args.language,
        title=args.title,
    )
