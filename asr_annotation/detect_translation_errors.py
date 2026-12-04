"""
Flag possibly-wrong reference translations by ensembling several speech-
translation models.

Inputs:
    ground-truth CSV       file_name,language,source_text,english_reference,...
                           (the references under audit)
    translation CSVs       file_name,language,translation (one per model, from translate.py)

A sentence has many correct translations, so the models are not voted word by
word (as ROVER does for ASR). Each reference is instead compared with every
model's translation by sentence-level similarity (sacrebleu), and is suspicious
when it is far from translations the models agree on. Every method below is
oriented so that higher = more suspicious.

Single methods:
    chrf_mean           1 - mean chrF of the reference vs each model (chrF is
                        averaged over both directions, so it is symmetric)
    chrf_best           1 - chrF vs the closest model: if the reference is right,
                        at least one good model usually comes close to it
    chrf_relative       how much further the reference is from the models than
                        the models are from each other (mean model-model chrF -
                        mean reference-model chrF), so hard audio where the
                        models disagree too is not blamed on the reference
    bleu_multi          1 - sentence BLEU of the reference, with every model's
                        translation as one of several references
    ter_min             TER (edits / words) vs the closest model
    content_error_rate  max(unsupported, missing) / reference content words, where
      unsupported         content words in the reference that NO model used
      missing             content words EVERY model used that the reference lacks
                        Content words skip function words and are lightly
                        stemmed; negations ("not", "never", "don't", ...) all count
                        as the word "not", so a dropped or added negation shows up.
    content_relative    unsupported + missing (counts), minus the mean number of
                        unsupported content words of each model against the other
                        models: word choices that differ more than the models'
                        own do
    length_deviation    |log(reference length / median model length)|, in characters

Ensembles, over the single methods in --ensemble-of:
    rank_mean           mean percentile rank (0 = least, 1 = most suspicious)
    rrf                 reciprocal rank fusion, sum 1/(60 + rank), scaled so a row
                        ranked first by every method scores 1
    vote                fraction of the methods that flag the row at their own
                        threshold

With --per-language, the ensembles rank rows within their language, so a
language the models translate poorly does not fill the top of the list.

Rows are written worst-first by the chosen method, with flagged = method >=
threshold (see DEFAULT_THRESHOLDS). suspect_words lists the word-level evidence:
"+word" unsupported, "-word" missing. If a planted-error key is given (from
make_planted_translation_errors.py), every method is evaluated against it.

All text is normalized before comparison (see detect_label_errors.NORMALIZERS).
"""

import os
import re
import csv
import math
import argparse
import statistics
from pathlib import Path

from sacrebleu.metrics import BLEU, CHRF, TER

from detect_label_errors import NORMALIZERS

BASE_METHODS = ["chrf_mean", "chrf_best", "chrf_relative", "bleu_multi", "ter_min",
                "content_error_rate", "content_relative", "length_deviation"]
ENSEMBLE_METHODS = ["rank_mean", "rrf", "vote"]
METHODS = BASE_METHODS + ENSEMBLE_METHODS
# One relative chrF, BLEU and TER at sentence level, plus both word-level methods
DEFAULT_ENSEMBLE_OF = ["chrf_relative", "bleu_multi", "ter_min", "content_error_rate",
                       "content_relative"]
DEFAULT_METHOD = "rank_mean"
# Calibrated on the planted test set (see TRANSLATION_COMMAND_LINE_README.md).
DEFAULT_THRESHOLDS = {
    "chrf_mean": 0.6, "chrf_best": 0.55, "chrf_relative": 0.3, "bleu_multi": 0.85,
    "ter_min": 0.6, "content_error_rate": 0.6, "content_relative": 4, "length_deviation": 0.3,
    "rank_mean": 0.85, "rrf": 0.55, "vote": 0.6,
}
RRF_K = 60

_chrf, _ter = CHRF(), TER()
_bleu = BLEU(effective_order=True)

# ---------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------

def make_normalizer(name="whisper"):
    """A NORMALIZERS entry, after straightening quotes and splitting on dashes."""
    base = NORMALIZERS[name]() if isinstance(name, str) else name

    def normalize(text):
        text = re.sub(r"[‘’ʼ]", "'", text or "")
        text = re.sub(r"[–—]", " ", text)
        return base(text)
    return normalize


STOPWORDS = set("""
a an the of to in on at for with by from and or but as than so if then into onto
about over under up down out off very just also too is are was were be been being
am do does did has have had will would shall should can could may might must that
this these those it its there here what which who whom whose s
""".split())
NEGATIONS = {"not", "no", "never", "nothing", "nobody", "none", "neither", "nor",
             "cannot", "dont", "doesnt", "didnt", "isnt", "arent", "wasnt", "werent",
             "cant", "wont", "couldnt", "shouldnt", "wouldnt", "havent", "hasnt",
             "hadnt", "mustnt", "n't"}


def word_key(word):
    """Comparison key of a normalized word: negations -> "not", light stemming."""
    word = word.replace("'", "") if word != "n't" else word
    if word in NEGATIONS:
        return "not"
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[:-len(suffix)]
    return word


def content_words(text):
    """[(key, word)] for the content words of a normalized text, in order."""
    out = []
    for word in text.split():
        key = word_key(word)
        if key == "not" or word not in STOPWORDS:
            out.append((key, word))
    return out


# ---------------------------------------------------------------------------
# Similarity
# ---------------------------------------------------------------------------

def pair_chrf(a, b):
    """Symmetric sentence chrF (0-100): the mean of both directions."""
    if not a and not b:
        return 100.0
    return (_chrf.sentence_score(a, [b]).score + _chrf.sentence_score(b, [a]).score) / 2


def ter_rate(hyp, ref):
    if not ref:
        return 0.0 if not hyp else 1.0
    return _ter.sentence_score(hyp, [ref]).score / 100


def content_disagreements(annotation, model_texts):
    """
    (unsupported, missing, n_content): reference content words no model used,
    content words every model used that the reference lacks, and the number of
    content words in the reference.
    """
    ann = content_words(annotation)
    models = [content_words(t) for t in model_texts]
    model_keys = [{k for k, _ in m} for m in models]
    ann_keys = {k for k, _ in ann}

    unsupported, seen = [], set()
    for key, word in ann:
        if key not in seen and not any(key in mk for mk in model_keys):
            unsupported.append(word)
        seen.add(key)

    shared = set.intersection(*model_keys) if model_keys else set()
    missing, seen = [], set()
    for key, word in models[0] if models else []:
        if key in shared and key not in ann_keys and key not in seen:
            missing.append(word)
        seen.add(key)
    return unsupported, missing, len(ann)


def score_translation(annotation, model_texts):
    """
    Score one reference against the model translations (all normalized
    strings). Returns a dict with every single method in BASE_METHODS, the
    consensus (medoid) translation, model_agreement and per-model chrF.
    """
    names = list(model_texts)
    texts = [model_texts[n] for n in names]

    ann_chrf = {n: pair_chrf(annotation, model_texts[n]) for n in names}
    model_pairs = {(i, j): pair_chrf(texts[i], texts[j])
                   for i in range(len(texts)) for j in range(i + 1, len(texts))}
    agreement = statistics.mean(model_pairs.values()) if model_pairs else 100.0

    # Consensus = the model translation closest to the other models (medoid)
    def centrality(i):
        return sum(v for (a, b), v in model_pairs.items() if i in (a, b))
    medoid = max(range(len(texts)), key=centrality)

    unsupported, missing, n_content = content_disagreements(annotation, texts)
    # Each model's own unsupported words against the others: normal lexical variation
    model_unsupported = [len(content_disagreements(texts[i], texts[:i] + texts[i + 1:])[0])
                         for i in range(len(texts))] if len(texts) > 1 else [0]
    lengths = [len(t) for t in texts]
    row = {
        "consensus_translation": texts[medoid],
        "consensus_model": names[medoid],
        "suspect_words": " ".join([f"+{w}" for w in unsupported] + [f"-{w}" for w in missing]),
        "chrf_mean": 1 - statistics.mean(ann_chrf.values()) / 100,
        "chrf_best": 1 - max(ann_chrf.values()) / 100,
        "chrf_relative": (agreement - statistics.mean(ann_chrf.values())) / 100,
        "bleu_multi": 1 - (_bleu.sentence_score(annotation, texts).score / 100
                           if annotation else 0.0),
        "ter_min": min(ter_rate(annotation, t) for t in texts),
        "content_error_rate": max(len(unsupported), len(missing)) / max(n_content, 1),
        "content_relative": len(unsupported) + len(missing) - statistics.mean(model_unsupported),
        "length_deviation": abs(math.log((len(annotation) + 1)
                                         / (statistics.median(lengths) + 1))),
        "unsupported_words": len(unsupported),
        "missing_words": len(missing),
        "model_agreement": agreement / 100,
    }
    row.update({f"chrf_{n}": v / 100 for n, v in ann_chrf.items()})
    return row


# ---------------------------------------------------------------------------
# Ensembles
# ---------------------------------------------------------------------------

def ranks_desc(values):
    """1-based ranks, highest value first; ties share their average rank."""
    order = sorted(range(len(values)), key=lambda i: -values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def add_ensembles(rows, ensemble_of, thresholds, per_language=False):
    """Add rank_mean, rrf and vote to every row (in place)."""
    groups = {}
    for r in rows:
        groups.setdefault(r["language"] if per_language else "", []).append(r)
    for group in groups.values():
        n = len(group)
        scale = len(rows) / n  # rrf ranks on the scale of all rows, so thresholds still apply
        rank_sum = [0.0] * n
        rrf = [0.0] * n
        for method in ensemble_of:
            ranks = ranks_desc([r[method] for r in group])
            for i, rank in enumerate(ranks):
                rank_sum[i] += (n - rank) / max(n - 1, 1)  # percentile: 1 = most suspicious
                rrf[i] += 1 / (RRF_K + 1 + (rank - 1) * scale)
        for i, r in enumerate(group):
            r["rank_mean"] = rank_sum[i] / len(ensemble_of)
            r["rrf"] = rrf[i] / (len(ensemble_of) / (RRF_K + 1))
    for r in rows:
        r["vote"] = sum(r[m] >= thresholds[m] for m in ensemble_of) / len(ensemble_of)


# ---------------------------------------------------------------------------
# Reading and scoring
# ---------------------------------------------------------------------------

def read_ground_truth(csv_path, reference_column="english_reference"):
    """file_name -> {"language", "source_text", "annotation"}."""
    with open(csv_path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if rows and reference_column not in rows[0]:
        raise ValueError(f"{csv_path} has no {reference_column!r} column")
    return {r["file_name"]: {"language": r.get("language", ""),
                             "source_text": r.get("source_text", ""),
                             "annotation": r[reference_column]} for r in rows}


def read_translations(csv_path):
    """file_name -> translation (column "translation", else "annotation")."""
    with open(csv_path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    column = "translation" if rows and "translation" in rows[0] else "annotation"
    return {r["file_name"]: r[column] for r in rows}


def resolve_thresholds(overrides=None):
    return {**DEFAULT_THRESHOLDS, **(overrides or {})}


def score_all(ground_truth_csv, translation_csvs, normalizer="whisper",
              reference_column="english_reference", ensemble_of=DEFAULT_ENSEMBLE_OF,
              per_language=False, thresholds=None):
    """
    Score every reference in ground_truth_csv against translation_csvs.
    Returns (rows, model_names); rows are unsorted and unflagged.
    """
    unknown = set(ensemble_of) - set(BASE_METHODS)
    if unknown or not ensemble_of:
        raise ValueError(f"ensemble_of must be a non-empty subset of {BASE_METHODS}")
    normalize = make_normalizer(normalizer)
    thresholds = resolve_thresholds(thresholds)

    ground_truth = read_ground_truth(ground_truth_csv, reference_column)
    models = {Path(p).stem: read_translations(p) for p in translation_csvs}
    if len(models) != len(translation_csvs):
        raise ValueError("Translation CSVs must have distinct file names (model names).")

    rows, skipped = [], 0
    for file_name, gt in ground_truth.items():
        model_texts = {name: normalize(texts[file_name])
                       for name, texts in models.items() if file_name in texts}
        if not model_texts:
            skipped += 1
            continue
        row = {"file_name": file_name, **gt, "num_models": len(model_texts)}
        row.update(score_translation(normalize(gt["annotation"]), model_texts))
        rows.append(row)
    if skipped:
        print(f"WARNING: {skipped} ground-truth files have no translation from any model.")
    if rows:
        add_ensembles(rows, ensemble_of, thresholds, per_language)
    return rows, list(models)


def detect_translation_errors(ground_truth_csv, translation_csvs, output_csv,
                              method=DEFAULT_METHOD, threshold=None, normalizer="whisper",
                              reference_column="english_reference",
                              ensemble_of=DEFAULT_ENSEMBLE_OF, per_language=False):
    """
    Score every reference against the model translations and write output_csv
    sorted worst-first by `method`, with flagged = method >= threshold (None:
    DEFAULT_THRESHOLDS[method]).

    Returns:
        list[dict]: the scored rows, worst-first.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    if threshold is None:
        threshold = DEFAULT_THRESHOLDS[method]

    rows, model_names = score_all(ground_truth_csv, translation_csvs, normalizer,
                                  reference_column, ensemble_of, per_language)
    for r in rows:
        r["flagged"] = r[method] >= threshold
    rows = ranked(rows, method)

    fieldnames = (
        ["file_name", "language", "source_text", "annotation", "consensus_translation",
         "consensus_model", "suspect_words", "flagged", "num_models"]
        + METHODS + ["unsupported_words", "missing_words", "model_agreement"]
        + [f"chrf_{name}" for name in model_names]
    )
    os.makedirs(os.path.dirname(str(output_csv)) or ".", exist_ok=True)
    with open(output_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, restval="")
        writer.writeheader()
        writer.writerows(rows)

    n_flagged = sum(r["flagged"] for r in rows)
    print(f"Scored {len(rows)} references with {len(model_names)} models: "
          f"{n_flagged} flagged ({method} >= {threshold}). Wrote {output_csv}")
    return rows


# ---------------------------------------------------------------------------
# Evaluation against planted errors
# ---------------------------------------------------------------------------

def read_key(key_csv):
    """file_name -> error_type."""
    with open(key_csv, newline="", encoding="utf-8") as fh:
        return {r["file_name"]: r["error_type"] for r in csv.DictReader(fh)}


def ranked(rows, method):
    """Rows worst-first by method; ties broken by file name, so the order is stable."""
    return sorted(rows, key=lambda r: (-r[method], r["file_name"]))


def average_precision(rows, method, planted):
    """
    Average precision of the ranking by method: sum over every distinct score of
    (recall gained there) x (precision at that score). Rows that tie are taken
    together, so the result doesn't depend on how ties are ordered.
    """
    order = ranked(rows, method)
    tp, prev_recall, total, i = 0, 0.0, 0.0, 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and order[j + 1][method] == order[i][method]:
            j += 1
        tp += sum(r["file_name"] in planted for r in order[i:j + 1])
        recall = tp / max(len(planted), 1)
        total += (recall - prev_recall) * tp / (j + 1)
        prev_recall, i = recall, j + 1
    return total


def evaluate_against_key(rows, key_csv, method=DEFAULT_METHOD, thresholds=None):
    """
    Print how well each method finds the planted errors in key_csv:

        P@K         precision of the top-K rows, K = number of planted errors
        AP          average precision of the whole ranking
        thr         the method's threshold
        prec/recall of flagging method >= thr
        recall per error type at that threshold

    then, for `method`, the same per language.
    """
    thresholds = resolve_thresholds(thresholds)
    key = read_key(key_csv)
    planted = set(key) & {r["file_name"] for r in rows}
    k = len(planted)
    error_types = sorted({key[f] for f in planted})

    print(f"\nDetection of {k} planted errors:")
    header = (f"{'method':<20}{'P@K':>6}{'AP':>6}{'thr':>7}{'flagged':>9}"
              f"{'prec':>7}{'recall':>8}")
    header += "".join(f"{t[:10]:>12}" for t in error_types)
    print(header)
    for m in METHODS:
        p_at_k = sum(r["file_name"] in planted for r in ranked(rows, m)[:k]) / max(k, 1)
        flagged = {r["file_name"] for r in rows if r[m] >= thresholds[m]}
        tp = len(flagged & planted)
        line = (f"{m:<20}{p_at_k:>6.2f}{average_precision(rows, m, planted):>6.2f}"
                f"{thresholds[m]:>7g}{len(flagged):>9}"
                f"{tp / len(flagged) if flagged else 0.0:>7.2f}{tp / max(k, 1):>8.2f}")
        for t in error_types:
            of_type = {f for f in planted if key[f] == t}
            line += f"{f'{len(of_type & flagged)}/{len(of_type)}':>12}"
        print(line)

    print(f"\nPer language ({method} >= {thresholds[method]:g}):")
    print(f"{'language':<14}{'rows':>6}{'planted':>9}{'flagged':>9}{'caught':>8}"
          f"{'prec':>7}{'recall':>8}{'agreement':>11}")
    for language in sorted({r["language"] for r in rows}):
        group = [r for r in rows if r["language"] == language]
        lp = {r["file_name"] for r in group} & planted
        flagged = {r["file_name"] for r in group if r[method] >= thresholds[method]}
        tp = len(flagged & lp)
        agreement = statistics.mean(r["model_agreement"] for r in group)
        print(f"{language:<14}{len(group):>6}{len(lp):>9}{len(flagged):>9}{tp:>8}"
              f"{tp / len(flagged) if flagged else 0.0:>7.2f}"
              f"{tp / len(lp) if lp else 0.0:>8.2f}{agreement:>11.2f}")
    print("(agreement = mean chrF between the models' translations: how hard the "
          "language is for them)")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Flag possibly-wrong reference translations using an ensemble of "
                    "speech-translation models."
    )
    parser.add_argument("--ground-truth-csv", required=True)
    parser.add_argument("--translations", nargs="+", required=True,
                        help="One translation CSV per model (from translate.py).")
    parser.add_argument("--output-csv", default="label_error_scores/translation_scores.csv")
    parser.add_argument("--reference-column", default="english_reference",
                        help="Ground-truth column holding the reference translation.")
    parser.add_argument("--method", default=DEFAULT_METHOD, choices=METHODS,
                        help=f"Method to sort and flag by (default: {DEFAULT_METHOD}).")
    parser.add_argument("--threshold", type=float, default=None,
                        help="flagged = method >= threshold (default: per method, see "
                             "DEFAULT_THRESHOLDS).")
    parser.add_argument("--ensemble-of", nargs="+", default=DEFAULT_ENSEMBLE_OF,
                        choices=BASE_METHODS,
                        help="Single methods combined by rank_mean, rrf and vote.")
    parser.add_argument("--per-language", action="store_true",
                        help="Ensembles rank rows within their language.")
    parser.add_argument("--normalizer", default="whisper", choices=sorted(NORMALIZERS),
                        help="Text normalization before scoring (default: whisper).")
    parser.add_argument("--planted-key", default=None,
                        help="Optional planted_errors_key CSV to evaluate detection.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    scored = detect_translation_errors(
        ground_truth_csv=args.ground_truth_csv,
        translation_csvs=args.translations,
        output_csv=args.output_csv,
        method=args.method,
        threshold=args.threshold,
        normalizer=args.normalizer,
        reference_column=args.reference_column,
        ensemble_of=args.ensemble_of,
        per_language=args.per_language,
    )
    if args.planted_key:
        overrides = {args.method: args.threshold} if args.threshold is not None else None
        evaluate_against_key(scored, args.planted_key, args.method, overrides)
