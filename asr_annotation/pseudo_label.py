"""
Generate annotations when none exist: a ROVER ensemble labels the utterances its
models agree on, and the rest go to a human through a CSV queue.

    build   transcripts/*.csv (from transcribe.py) ->
                <output-dir>/auto_labels.csv    file_name,annotation   (no human needed)
                <output-dir>/review_queue.csv   rows for a human to fill in
                <output-dir>/utterances.csv     every row with its tier and model
                                                transcripts (read by annotate_queue.py)
                <output-dir>/build.json         the language and settings used
    merge   auto_labels.csv + human_labels.csv (exported from annotate_queue.py's
            page) and/or the filled review_queue.csv ->
                <output-dir>/final_labels.csv   file_name,annotation,source,language
            source is auto (the models agreed), person (annotated, or an auto
            label a person corrected) or vote (--autocomplete: a queue row nobody
            annotated, given its ROVER label; also listed in autocompleted.csv)

Each utterance is put in a tier by its number of contested words (ROVER words
whose share of the model votes is below --min-agreement; the default 1.0 means
any word the models did not vote for unanimously):

    auto        0 contested words           ROVER output is the label
    review      1-2 contested words         human checks the [A|B] words only
    transcribe  3+ contested, a model gave  human transcribes, using the
                no text, or a digit is      ROVER draft as a starting point
                left in the output

Agreement is judged on normalized text (the "compare view"; for English, Whisper's
normalizer), so "Mr." vs "MISTER" or "6" vs "SIX" is not a disagreement. The label
text itself comes from a separate ROVER over LibriSpeech-style text (the "output
view": uppercase, no punctuation, apostrophes kept), where the two CTC models
usually outvote Whisper's formatting.

Other languages (--language): the compare view is language-neutral (Unicode
cleanup, lowercase, no punctuation) and the labels are written the same way as
English ones, uppercase with no punctuation, in the language's own script. Chinese,
Japanese, Thai, Lao, Khmer and Myanmar are compared and voted on character by
character, since they don't put spaces between words. An empty --language means the
models detected the language: the language-neutral normalizer is used.

Spot check (--spot-check): a random sample of the auto tier is also put in front of
the annotator (marked spot_check in utterances.csv, interleaved with the queue). The
auto label stays unless a person corrects it, and merge reports how many of the
checked ones were wrong (spot_check.csv), which estimates the auto tier's accuracy
without true labels.

Calibration: the default cut-offs were chosen on LibriSpeech dev-clean, where
the auto tier came out at ~0.4% WER. For a new kind of data, hand-label
~100-200 utterances and run `build --true-labels` on them first to check that
the auto tier is accurate enough before trusting it.
"""

import os
import re
import csv
import json
import random
import argparse
import unicodedata
from pathlib import Path

from detect_label_errors import (
    NORMALIZER_CHOICES, is_english, join_tokens, make_normalizer, read_annotations, rover,
    rover_slots, segment, vote, word_errors,
)

TIERS = ["auto", "review", "transcribe"]
# Tolerance when comparing vote shares to --min-agreement, so 0.67 accepts 2 of 3
AGREEMENT_EPS = 0.01


def librispeech_style(text):
    """Uppercase, hyphens/dashes to spaces, keep apostrophes, drop other punctuation."""
    text = text.upper().replace("’", "'").replace("‘", "'")
    text = re.sub(r"[-–—]", " ", text)
    text = re.sub(r"[^A-Z0-9' ]", "", text)
    words = [w.strip("'") for w in text.split()]
    return " ".join(w for w in words if w)


def unicode_label_style(text):
    """
    librispeech_style for any script: NFKC, uppercase, dashes to spaces, apostrophes
    kept, other punctuation and symbols dropped, combining marks kept; characters of
    scripts written without spaces are split apart (see segment), so .split() gives the
    voting units.
    """
    text = unicodedata.normalize("NFKC", text).upper().replace("’", "'").replace("‘", "'")
    out = []
    for ch in text:
        cat = unicodedata.category(ch)
        if cat == "Pd" or ch.isspace():
            out.append(" ")
        elif cat[0] in "LMN" or ch == "'":
            out.append(ch)
    words = [w.strip("'") for w in segment("".join(out)).split()]
    return " ".join(w for w in words if w)


def label_style(text, language="en"):
    """The output view of a text: librispeech_style for English, else unicode_label_style."""
    return librispeech_style(text) if is_english(language) else unicode_label_style(text)


def as_label(text, language="en"):
    """A text written the way labels are (label_style, joined back up with join_tokens)."""
    return join_tokens(label_style(text, language).split())


def draft_with_markup(slots):
    """
    Voted text plus a markup version where contested slots read [WINNER|OTHER],
    with "-" standing for "no word", e.g. "BETTER [PLANE|PLAN] THE".
    """
    words, marked = [], []
    for votes in slots:
        winner, fraction = vote(votes)
        if winner is not None:
            words.append(winner)
        if fraction < 1.0:
            options = []
            for v in [winner] + votes:
                if v not in options:
                    options.append(v)
            marked.append("[" + "|".join("-" if v is None else v for v in options) + "]")
        elif winner is not None:
            marked.append(winner)
    return join_tokens(words), " ".join(marked)


def needs_transcription(label, out_hyps):
    """A model gave no text, or a digit survived (LibriSpeech spells numbers out)."""
    return any(not h for h in out_hyps) or bool(re.search(r"\d", label))


def assign_tier(contested, forced, auto_max, review_max):
    if forced:
        return "transcribe"
    if contested <= auto_max:
        return "auto"
    if contested <= review_max:
        return "review"
    return "transcribe"


def is_contested(share, min_agreement):
    """A word is contested when its share of the model votes is below min_agreement."""
    return share < min_agreement - AGREEMENT_EPS


def label_utterances(models, compare, auto_max=0, review_max=2, min_agreement=1.0,
                     language="en"):
    """
    Label every file transcribed by all models.

    Args:
        models: {model_name: {file_name: raw transcript}}.
        compare: normalizer for the compare view (str -> str).
        min_agreement: share of the model votes a word needs to be uncontested.
        language: the audio's language, for the output view (label_style).

    Returns:
        list[dict] with file_name, tier, num_contested, label (plain ROVER
        text), draft (with [A|B] markup) and raw transcripts per model.
    """
    common = set.intersection(*(set(t) for t in models.values()))
    partial = set.union(*(set(t) for t in models.values())) - common
    if partial:
        print(f"WARNING: {len(partial)} files lack a transcript from some model; skipped.")

    rows = []
    for f in sorted(common):
        raw = {name: texts[f] for name, texts in models.items()}
        out_hyps = [label_style(t, language).split() for t in raw.values()]
        cmp_hyps = [compare(t).split() for t in raw.values()]

        label, draft = draft_with_markup(rover_slots(out_hyps))
        _, cmp_conf = rover(cmp_hyps)
        contested = sum(is_contested(c, min_agreement) for c in cmp_conf)
        forced = needs_transcription(label, out_hyps)

        rows.append({
            "file_name": f,
            "tier": assign_tier(contested, forced, auto_max, review_max),
            "num_contested": contested,
            "forced": forced,
            "label": label,
            "draft": draft,
            **{f"model_{name}": t for name, t in raw.items()},
        })
    return rows


def write_csv(path, rows, fieldnames):
    os.makedirs(os.path.dirname(str(path)) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def print_summary(rows):
    total_words = sum(len(r["label"].split()) for r in rows) or 1
    print(f"\n{'tier':<12}{'utterances':>12}{'share':>9}{'word share':>12}")
    for tier in TIERS:
        sub = [r for r in rows if r["tier"] == tier]
        words = sum(len(r["label"].split()) for r in sub)
        print(f"{tier:<12}{len(sub):>12}{len(sub) / len(rows):>9.1%}{words / total_words:>12.1%}")


def calibration_report(rows, true_csv, compare, auto_max, review_max, language="en"):
    """Accuracy of the ROVER label per tier, and coverage vs WER per cut-off."""
    true = read_annotations(true_csv)
    scored = [r for r in rows if r["file_name"] in true]
    if not scored:
        print(f"\nNo files in {true_csv} match the transcripts; skipping calibration.")
        return
    for r in scored:
        ref = compare(true[r["file_name"]]).split()
        r["_errs"] = word_errors(ref, compare(r["label"]).split())
        r["_words"] = len(ref)

    def wer(sub):
        return sum(r["_errs"] for r in sub) / max(sum(r["_words"] for r in sub), 1)

    print(f"\nCalibration against {true_csv} ({len(scored)} utterances), "
          f"WER of the ROVER label:")
    print(f"{'tier':<12}{'utterances':>12}{'WER':>9}{'with errors':>13}")
    for tier in TIERS:
        sub = [r for r in scored if r["tier"] == tier]
        print(f"{tier:<12}{len(sub):>12}{wer(sub):>9.2%}{sum(r['_errs'] > 0 for r in sub):>13}")

    print("\nIf auto accepted up to N contested words:")
    print(f"{'N':<4}{'auto share':>12}{'auto WER':>10}")
    for n in range(4):
        sub = [r for r in scored
               if assign_tier(r["num_contested"], r["forced"], n, max(n, review_max)) == "auto"]
        print(f"{n:<4}{len(sub) / len(scored):>12.1%}{wer(sub):>10.2%}")

    wrong = [r for r in scored if r["tier"] == "auto" and r["_errs"]]
    if wrong:
        print(f"\nAuto labels that differ from {true_csv}:")
        for r in wrong:
            print(f"  {r['file_name']}\n    TRUE : {as_label(true[r['file_name']], language)}"
                  f"\n    LABEL: {r['label']}")


def build_settings(output_dir):
    """What build wrote to build.json ({} for a build made before it existed: English)."""
    try:
        return json.loads((Path(output_dir) / "build.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def spot_sample(auto_rows, fraction, at_least=20, at_most=100, seed=0):
    """The auto rows to spot-check: fraction of them, clamped to [at_least, at_most]."""
    if fraction <= 0 or not auto_rows:
        return []
    n = round(fraction * len(auto_rows))
    n = min(max(n, at_least), at_most, len(auto_rows))
    return random.Random(seed).sample(auto_rows, n)


def interleave(queue, extra):
    """extra spread evenly through queue (so a sample is checked wherever a person stops)."""
    out, slots = list(queue), len(extra) + 1
    for i, row in reversed(list(enumerate(extra))):
        out.insert(round((i + 1) * len(queue) / slots), row)
    return out


def build(transcript_csvs, output_dir, true_labels=None, auto_max=0, review_max=2,
          normalizer="auto", min_agreement=1.0, language="en", spot_check=0.0,
          spot_min=20, spot_max=100, seed=0):
    """
    Write auto_labels.csv, review_queue.csv, utterances.csv and build.json into
    output_dir. language: the audio's language code ("" if the models detected it).
    spot_check: share of the auto tier to put in front of a person too (0: none),
    at least spot_min and at most spot_max clips.
    """
    if review_max < auto_max:
        raise ValueError("review_max must be >= auto_max")
    if not 0 < min_agreement <= 1:
        raise ValueError("min_agreement must be in (0, 1]")
    if not 0 <= spot_check <= 1:
        raise ValueError("spot_check must be in [0, 1]")
    models = {Path(p).stem: read_annotations(p) for p in transcript_csvs}
    if len(models) != len(transcript_csvs):
        raise ValueError("Transcript CSVs must have distinct file names (model names).")
    if len(models) < 3:
        print("WARNING: with fewer than 3 models, votes cannot break disagreements.")
    compare = make_normalizer(normalizer, language)

    rows = label_utterances(models, compare, auto_max, review_max, min_agreement, language)

    auto = [{"file_name": r["file_name"], "annotation": r["label"]}
            for r in rows if r["tier"] == "auto"]
    write_csv(Path(output_dir) / "auto_labels.csv", auto, ["file_name", "annotation"])

    queue = sorted((r for r in rows if r["tier"] != "auto"),
                   key=lambda r: (TIERS.index(r["tier"]), r["num_contested"], r["file_name"]))
    for r in queue:
        r["human_annotation"] = ""
    fields = (["file_name", "tier", "num_contested", "draft", "label"]
              + [f"model_{name}" for name in models] + ["human_annotation"])
    write_csv(Path(output_dir) / "review_queue.csv", queue, fields)

    # Every row, queue order first (with the spot checks spread through it), for
    # annotate_queue.py
    auto_rows = [r for r in rows if r["tier"] == "auto"]
    spot = spot_sample(auto_rows, spot_check, spot_min, spot_max, seed)
    spot_files = {r["file_name"] for r in spot}
    spot = sorted(spot, key=lambda r: r["file_name"])
    everything = (interleave(queue, spot)
                  + [r for r in auto_rows if r["file_name"] not in spot_files])
    for r in everything:
        r["min_agreement"] = min_agreement
        r["spot_check"] = int(r["file_name"] in spot_files)
    write_csv(Path(output_dir) / "utterances.csv", everything,
              ["file_name", "tier", "num_contested", "min_agreement", "spot_check", "label"]
              + [f"model_{name}" for name in models])
    with open(Path(output_dir) / "build.json", "w", encoding="utf-8") as fh:
        json.dump({"language": language, "normalizer": normalizer,
                   "min_agreement": min_agreement, "auto_max": auto_max,
                   "review_max": review_max, "spot_check": spot_check,
                   "spot_checks": len(spot), "models": list(models)}, fh, indent=2)

    print(f"Labelled {len(rows)} utterances with {len(models)} models "
          f"(auto <= {auto_max} contested words, review <= {review_max}; "
          f"a word is contested below {min_agreement:g} agreement).")
    print_summary(rows)
    print(f"\nWrote {len(auto)} rows to {Path(output_dir) / 'auto_labels.csv'}")
    print(f"Wrote {len(queue)} rows to {Path(output_dir) / 'review_queue.csv'}")
    print(f"Wrote {len(everything)} rows to {Path(output_dir) / 'utterances.csv'} "
          f"(build the annotation page with annotate_queue.py, then run merge)")
    if spot:
        print(f"  {len(spot)} auto rows are marked for a spot check")

    if true_labels:
        calibration_report(rows, true_labels, compare, auto_max, review_max, language)
    return rows


def merge(output_dir, allow_incomplete=False, human_labels=None, autocomplete=False):
    """
    Combine the auto labels with the human ones into final_labels.csv.

    Human labels come from human_labels.csv (exported from annotate_queue.py's
    page; default <output_dir>/human_labels.csv, used if it exists) and from the
    human_annotation column of review_queue.csv. The page's export wins over the
    queue CSV, and either wins over an auto label (a spot-check correction).

    autocomplete: queue rows that no human annotated get their ROVER label
    instead (listed in <output_dir>/autocompleted.csv); human labels still win.
    """
    out = Path(output_dir)
    settings = build_settings(out)
    language = settings.get("language", "en")
    labels = read_annotations(out / "auto_labels.csv")
    auto_files = set(labels)
    auto_labels = dict(labels)
    with open(out / "review_queue.csv", newline="", encoding="utf-8") as fh:
        queue = list(csv.DictReader(fh))

    page = {}
    page_csv = Path(human_labels) if human_labels else out / "human_labels.csv"
    if page_csv.exists():
        page = {f: as_label(a, language) for f, a in read_annotations(page_csv).items()}
        page = {f: a for f, a in page.items() if a}
    elif human_labels:
        raise SystemExit(f"{page_csv} not found")

    from_queue_csv, unfilled, filled = 0, [], []
    for r in queue:
        f = r["file_name"]
        if f in auto_files:
            raise ValueError(f"{f} is in both auto_labels.csv and review_queue.csv")
        text = as_label(r.get("human_annotation") or "", language)
        if f in page:
            continue
        if text:
            labels[f] = text
            from_queue_csv += 1
        elif autocomplete and as_label(r["label"], language):
            labels[f] = as_label(r["label"], language)
            filled.append({"file_name": f, "tier": r["tier"], "annotation": labels[f]})
        else:
            unfilled.append(f)

    known = auto_files | {r["file_name"] for r in queue}
    unknown = set(page) - known
    if unknown:
        print(f"WARNING: {len(unknown)} files in {page_csv} are not in this build "
              f"and are ignored, e.g. {', '.join(sorted(unknown)[:3])}")
    corrected = sum(f in auto_files and labels[f] != page[f] for f in page)
    for f in set(page) - unknown:
        labels[f] = page[f]

    if unfilled and not allow_incomplete and not autocomplete:
        raise SystemExit(
            f"{len(unfilled)} queue rows have no human label (in {page_csv.name} or "
            f"review_queue.csv), e.g. {', '.join(unfilled[:5])}. Annotate them, pass "
            f"--autocomplete to give them the ROVER label, or pass --allow-incomplete "
            f"to write only the finished rows."
        )

    vote_files = {r["file_name"] for r in filled}
    sources = {f: "vote" if f in vote_files
               else "auto" if f in auto_files and labels[f] == auto_labels[f] else "person"
               for f in labels}
    rows = [{"file_name": f, "annotation": a, "source": sources[f], "language": language}
            for f, a in sorted(labels.items())]
    write_csv(out / "final_labels.csv", rows, ["file_name", "annotation", "source", "language"])
    spot = spot_check_report(out, page, auto_labels, settings)
    # Which rows have a machine label from the queue (read by evaluate_pseudo_labels.py)
    filled_csv = out / "autocompleted.csv"
    if filled:
        write_csv(filled_csv, filled, ["file_name", "tier", "annotation"])
    elif filled_csv.exists():
        filled_csv.unlink()
    from_page = len(set(page) - unknown - auto_files)
    print(f"Wrote {len(rows)} rows to {out / 'final_labels.csv'}"
          + (f" ({len(unfilled)} unfilled queue rows left out)" if unfilled else ""))
    print(f"  auto: {len(auto_files)} ({corrected} corrected on the page), "
          f"page: {from_page}, review_queue.csv: {from_queue_csv}"
          + (f", autocompleted with the ROVER label: {len(filled)}" if autocomplete else ""))
    if filled:
        print(f"Wrote {len(filled)} rows to {filled_csv} (the autocompleted ones)")
    if autocomplete and unfilled:
        print(f"  {len(unfilled)} queue rows have no ROVER label to use and were left out, "
              f"e.g. {', '.join(unfilled[:5])}")
    if spot is not None:
        print(spot)
    return rows


def spot_check_report(out, page, auto_labels, settings):
    """
    Write spot_check.csv (the spot-check rows a person submitted: the auto label, theirs,
    and the word errors between them) and return a one-line summary, or None when the
    build has no spot checks.
    """
    path = out / "spot_check.csv"
    with open(out / "utterances.csv", newline="", encoding="utf-8") as fh:
        marked = [r["file_name"] for r in csv.DictReader(fh) if r.get("spot_check") == "1"]
    if not marked:
        if path.exists():
            path.unlink()
        return None
    compare = make_normalizer(settings.get("normalizer", "auto"), settings.get("language", "en"))
    rows = []
    for f in marked:
        if f not in page or f not in auto_labels:
            continue
        ref, hyp = compare(page[f]).split(), compare(auto_labels[f]).split()
        rows.append({"file_name": f, "auto_label": auto_labels[f], "checked_label": page[f],
                     "words": len(ref), "errors": word_errors(ref, hyp)})
    write_csv(path, rows, ["file_name", "auto_label", "checked_label", "words", "errors"])
    if not rows:
        return f"Spot check: none of the {len(marked)} spot-check clips has been checked yet."
    words = sum(r["words"] for r in rows) or 1
    errors = sum(r["errors"] for r in rows)
    wrong = sum(r["errors"] > 0 for r in rows)
    return (f"Spot check: {len(rows)} of {len(marked)} auto labels checked; {wrong} corrected; "
            f"word error rate of the checked auto labels {errors / words:.2%} "
            f"(wrote {path})")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate annotations with a ROVER ensemble plus a human review queue."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    b = sub.add_parser("build", help="Write auto_labels.csv and review_queue.csv.")
    b.add_argument("--transcripts", nargs="+", required=True,
                   help="One transcript CSV per model (from transcribe.py).")
    b.add_argument("--output-dir", default="pseudo_labels")
    b.add_argument("--true-labels", default=None,
                   help="Optional hand-labelled CSV (file_name,annotation) for calibration.")
    b.add_argument("--auto-max-contested", type=int, default=0)
    b.add_argument("--review-max-contested", type=int, default=2)
    b.add_argument("--normalizer", default="auto", choices=NORMALIZER_CHOICES,
                   help="Compare-view normalizer (default: auto = whisper for English, "
                        "unicode for other languages).")
    b.add_argument("--language", default="en",
                   help="Language of the audio, e.g. en or zh; empty if the models "
                        "detected it (default: en).")
    b.add_argument("--spot-check", type=float, default=0.0,
                   help="Share of the auto tier to also put in front of a person, to "
                        "measure its accuracy (default 0: none).")
    b.add_argument("--spot-check-min", type=int, default=20)
    b.add_argument("--spot-check-max", type=int, default=100)
    b.add_argument("--seed", type=int, default=0, help="Seed for the spot-check sample.")
    b.add_argument("--min-agreement", type=float, default=1.0,
                   help="Share of the model votes a word needs to count as agreed "
                        "(default 1.0: unanimous; 0.6 accepts 2 of 3 models).")

    m = sub.add_parser("merge", help="Combine auto labels and the human labels.")
    m.add_argument("--output-dir", default="pseudo_labels")
    m.add_argument("--human-labels", default=None,
                   help="CSV exported from annotate_queue.py's page "
                        "(default: <output-dir>/human_labels.csv, if it exists).")
    m.add_argument("--allow-incomplete", action="store_true")
    m.add_argument("--autocomplete", action="store_true",
                   help="Give every queue row no human annotated its ROVER label "
                        "(human labels still win).")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.command == "build":
        build(args.transcripts, args.output_dir, args.true_labels,
              args.auto_max_contested, args.review_max_contested, args.normalizer,
              args.min_agreement, args.language, args.spot_check, args.spot_check_min,
              args.spot_check_max, args.seed)
    else:
        merge(args.output_dir, args.allow_incomplete, args.human_labels, args.autocomplete)
