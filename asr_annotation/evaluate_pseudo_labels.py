"""
Score the labels written by `pseudo_label.py merge` against true labels.

Inputs (from the --output-dir of pseudo_label.py):
    final_labels.csv    file_name,annotation   (from merge; may be incomplete)
    auto_labels.csv     the auto tier and its ROVER labels      (from build)
    review_queue.csv    the queue's tiers and ROVER drafts      (from build)
and a true-labels CSV (file_name,annotation).

Every utterance of the build is put in one group by where its final label came
from:

    auto                    auto label, unchanged
    auto, corrected         auto label changed by a human (spot-check)
    human: review / transcribe
                            queue rows a human annotated
    autocompleted: review / transcribe
                            queue rows given their ROVER label (merge
                            --autocomplete, listed in autocompleted.csv)
    unlabelled: review / transcribe
                            queue rows not in final_labels.csv yet (merge
                            --allow-incomplete)

For each group the report gives the WER of the final label and, for
comparison, of the ROVER draft on the same rows (what a human changed). It ends
with the coverage, the WER over every labelled row, and the WER the full set
would have if the unlabelled rows kept their ROVER draft. Text is normalized
the same way as everywhere else in the pipeline before scoring.

Usage:
    python evaluate_pseudo_labels.py --output-dir pseudo_labels_nsc \\
        --true-labels ../DATA/nsc_test.csv [--output-csv evaluation.csv]
"""

import csv
import argparse
from pathlib import Path

from detect_label_errors import NORMALIZER_CHOICES, make_normalizer, read_annotations, word_errors
from pseudo_label import build_settings, write_csv

GROUPS = ["auto", "auto, corrected", "human: review", "human: transcribe",
          "autocompleted: review", "autocompleted: transcribe",
          "unlabelled: review", "unlabelled: transcribe"]


def load_build(output_dir):
    """file_name -> (tier, ROVER label) for every utterance of the build."""
    out = Path(output_dir)
    rows = {f: ("auto", a) for f, a in read_annotations(out / "auto_labels.csv").items()}
    with open(out / "review_queue.csv", newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows[r["file_name"]] = (r["tier"], r["label"])
    return rows


def score_rows(build, final, truth, norm, filled=()):
    """One dict per utterance in both the build and truth, with its group and errors."""
    rows = []
    for f in sorted(set(build) & set(truth)):
        tier, draft = build[f]
        ref = norm(truth[f]).split()
        label = final.get(f)
        if label is None:
            group = f"unlabelled: {tier}"
        elif tier == "auto":
            group = "auto" if label == draft else "auto, corrected"
        elif f in filled:
            group = f"autocompleted: {tier}"
        else:
            group = f"human: {tier}"
        rows.append({
            "file_name": f,
            "tier": tier,
            "group": group,
            "words": len(ref),
            "errors": word_errors(ref, norm(label).split()) if label is not None else "",
            "draft_errors": word_errors(ref, norm(draft).split()),
            "final_label": label if label is not None else "",
            "draft_label": draft,
            "true_label": truth[f],
        })
    return rows


def wer(rows, key):
    return sum(r[key] for r in rows) / max(sum(r["words"] for r in rows), 1)


def fmt_wer(rows, key):
    return f"{wer(rows, key):.2%}" if rows else "–"


def evaluate(output_dir, true_labels, normalizer="auto", output_csv=None, show=10,
             language=None):
    """
    Print the report; optionally write one row per utterance to output_csv.
    language: the audio's language (default: the one the build was made for).
    """
    out = Path(output_dir)
    if language is None:
        language = build_settings(out).get("language", "en")
    norm = make_normalizer(normalizer, language)
    build = load_build(out)
    final = read_annotations(out / "final_labels.csv")
    truth = read_annotations(true_labels)
    filled_csv = out / "autocompleted.csv"
    filled = set(read_annotations(filled_csv)) if filled_csv.exists() else set()

    rows = score_rows(build, final, truth, norm, filled)
    if not rows:
        raise SystemExit(f"No file of the build in {output_dir} is in {true_labels}.")
    no_truth = set(build) - set(truth)
    if no_truth:
        print(f"WARNING: {len(no_truth)} files of the build have no true label; not scored.")
    stray = set(final) - set(build)
    if stray:
        print(f"WARNING: {len(stray)} files in final_labels.csv are not in this build; not scored.")

    labelled = [r for r in rows if r["errors"] != ""]
    unlabelled = [r for r in rows if r["errors"] == ""]

    print(f"Final labels in {out / 'final_labels.csv'} vs {true_labels}\n")
    print(f"{'group':<27}{'utterances':>11}{'words':>8}{'final WER':>11}{'draft WER':>11}"
          f"{'with errors':>13}")
    for group in GROUPS:
        sub = [r for r in rows if r["group"] == group]
        if not sub:
            continue
        done = sub[0]["errors"] != ""
        print(f"{group:<27}{len(sub):>11}{sum(r['words'] for r in sub):>8}"
              f"{fmt_wer(sub, 'errors') if done else '–':>11}{fmt_wer(sub, 'draft_errors'):>11}"
              f"{sum(r['errors'] > 0 for r in sub) if done else '–':>13}")
    print(f"{'labelled (all above)':<27}{len(labelled):>11}{sum(r['words'] for r in labelled):>8}"
          f"{fmt_wer(labelled, 'errors'):>11}{fmt_wer(labelled, 'draft_errors'):>11}"
          f"{sum(r['errors'] > 0 for r in labelled):>13}")

    print(f"\nCoverage: {len(labelled)} / {len(rows)} utterances labelled "
          f"({len(labelled) / len(rows):.1%}).")
    print(f"WER of the labelled rows: {fmt_wer(labelled, 'errors')} "
          f"(their ROVER drafts: {fmt_wer(labelled, 'draft_errors')}).")
    if unlabelled:
        full = sum(r["errors"] for r in labelled) + sum(r["draft_errors"] for r in unlabelled)
        print(f"WER of the full set if the {len(unlabelled)} unlabelled rows kept their "
              f"ROVER draft: {full / max(sum(r['words'] for r in rows), 1):.2%}")

    wrong = sorted((r for r in labelled if r["errors"]), key=lambda r: -r["errors"])
    if wrong and show:
        print(f"\nLabelled rows that differ most from {true_labels} "
              f"({min(show, len(wrong))} of {len(wrong)}):")
        for r in wrong[:show]:
            print(f"  {r['file_name']}  [{r['group']}, {r['errors']} errors]\n"
                  f"    TRUE : {r['true_label']}\n    FINAL: {r['final_label']}")

    if output_csv:
        write_csv(output_csv, rows, list(rows[0]))
        print(f"\nWrote {len(rows)} rows to {output_csv}")
    return rows


def parse_args():
    parser = argparse.ArgumentParser(
        description="Score the labels from `pseudo_label.py merge` against true labels."
    )
    parser.add_argument("--output-dir", default="pseudo_labels",
                        help="The --output-dir of `pseudo_label.py build` and `merge`.")
    parser.add_argument("--true-labels", required=True,
                        help="CSV of true labels (file_name,annotation).")
    parser.add_argument("--normalizer", default="auto", choices=NORMALIZER_CHOICES,
                        help="Text normalization before scoring (default: auto = whisper for "
                             "English, unicode for other languages).")
    parser.add_argument("--language", default=None,
                        help="Language of the audio (default: the one given to build).")
    parser.add_argument("--output-csv", default=None,
                        help="Optional CSV with one row per utterance (group, errors, labels).")
    parser.add_argument("--show", type=int, default=10,
                        help="How many of the worst labelled rows to print (default 10).")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate(args.output_dir, args.true_labels, args.normalizer, args.output_csv, args.show,
             args.language)
