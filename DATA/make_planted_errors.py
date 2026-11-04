"""
Build a test ground-truth CSV with planted annotation errors.

    source_csv  (file_name,annotation,...)
        -> output_csv  (file_name,annotation)
           with num_errors annotations corrupted
        -> key_csv  (file_name,error_type,original,corrupted)
           the answer key, for scoring how many planted errors get detected

Parameters come from a JSON file passed with --params; any parameter it leaves
out takes its value from DEFAULTS. Paths are relative to the current directory.

    python make_planted_errors.py --params nsc_planted_parameters.json

Error types range from blatant to subtle, so detection can be judged per type:

    swap          annotation replaced by another utterance's annotation
    random_words  every word replaced by a random corpus word (same length)
    substitute    num_edits words replaced by random corpus words
    delete        num_edits words removed
    insert        num_edits random corpus words inserted
"""

import csv
import json
import random
import argparse

DEFAULTS = {
    "source_csv": "nsc_noisy.csv",
    "output_csv": "nscp_noisy.csv",
    "key_csv": "planted_errors_key_nscp_noisy.csv",
    "num_errors": 25,
    "num_edits": 2,  # words touched by substitute / delete / insert
    "seed": 42,
    "error_types": ["swap", "random_words", "substitute", "delete", "insert"],
}
KNOWN_ERROR_TYPES = {"swap", "random_words", "substitute", "delete", "insert"}


def load_params(params_json):
    """DEFAULTS, overridden by whatever the JSON file sets."""
    params = dict(DEFAULTS)
    if params_json:
        with open(params_json, encoding="utf-8") as fh:
            given = json.load(fh)
        unknown = set(given) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"Unknown parameters in {params_json}: {sorted(unknown)}")
        params.update(given)

    bad_types = set(params["error_types"]) - KNOWN_ERROR_TYPES
    if bad_types or not params["error_types"]:
        raise ValueError(f"error_types must be a non-empty subset of "
                         f"{sorted(KNOWN_ERROR_TYPES)}, got {params['error_types']}")
    return params


def corrupt(text, error_type, all_annotations, vocab, rng, num_edits):
    words = text.split()

    if error_type == "swap":
        return rng.choice([a for a in all_annotations if a != text])

    if error_type == "random_words":
        return " ".join(rng.choice(vocab) for _ in words)

    # Too short to delete num_edits words and keep at least one: substitute instead.
    if error_type == "delete" and len(words) <= num_edits:
        error_type = "substitute"

    if error_type == "substitute":
        for i in rng.sample(range(len(words)), min(num_edits, len(words))):
            words[i] = rng.choice([v for v in vocab if v != words[i]])
    elif error_type == "delete":
        for i in sorted(rng.sample(range(len(words)), num_edits), reverse=True):
            del words[i]
    elif error_type == "insert":
        for _ in range(num_edits):
            words.insert(rng.randint(0, len(words)), rng.choice(vocab))
    else:
        raise ValueError(f"Unknown error type {error_type!r}")
    return " ".join(words)


def make_planted_errors(params):
    rng = random.Random(params["seed"])
    error_types = params["error_types"]

    with open(params["source_csv"], newline="", encoding="utf-8") as fh:
        rows = [{"file_name": r["file_name"], "annotation": r["annotation"]}
                for r in csv.DictReader(fh)]

    all_annotations = [r["annotation"] for r in rows]
    vocab = sorted({w for a in all_annotations for w in a.split()})

    # Spread the error types evenly over the sampled rows.
    picked = rng.sample(range(len(rows)), params["num_errors"])
    key = []
    for n, idx in enumerate(picked):
        error_type = error_types[n % len(error_types)]
        original = rows[idx]["annotation"]
        corrupted = original
        while corrupted == original:
            corrupted = corrupt(original, error_type, all_annotations, vocab, rng,
                                params["num_edits"])
        rows[idx]["annotation"] = corrupted
        key.append({"file_name": rows[idx]["file_name"], "error_type": error_type,
                    "original": original, "corrupted": corrupted})

    with open(params["output_csv"], "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["file_name", "annotation"])
        writer.writeheader()
        writer.writerows(rows)

    key.sort(key=lambda r: r["file_name"])
    with open(params["key_csv"], "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["file_name", "error_type", "original", "corrupted"]
        )
        writer.writeheader()
        writer.writerows(key)

    print(f"Wrote {len(rows)} rows ({params['num_errors']} corrupted) to {params['output_csv']}")
    print(f"Wrote answer key to {params['key_csv']}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plant known errors into a correct label set and write an answer key."
    )
    parser.add_argument("--params", default=None,
                        help="JSON file of parameters; any left out use the defaults "
                             "in DEFAULTS.")
    return parser.parse_args()


if __name__ == "__main__":
    make_planted_errors(load_params(parse_args().params))
