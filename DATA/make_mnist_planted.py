"""
Build a planted-error MNIST set: the clean 500 plus 25 wrongly labelled copies.

    mnist_500/ + mnist_500.csv
        -> mnist_planted/                  all 500 originals + 25 copies named
                                           <original stem>_missing.png
        -> mnist_planted.csv               (file_name,annotation), 525 rows; the
                                           copies carry a wrong digit
        -> planted_errors_key_mnist.csv    (file_name,original_file,original,corrupted)
                                           the answer key, for scoring detection

Each copy is pixel-identical to its original, so the original and the copy form
a pair of identical images with conflicting labels.

    python make_mnist_planted.py
"""

import csv
import random
import shutil
from pathlib import Path

# Paths relative to this script
BASE_DIR = Path(__file__).resolve().parent
SOURCE_DIR = BASE_DIR / "mnist_500"
SOURCE_CSV = BASE_DIR / "mnist_500.csv"
OUTPUT_DIR = BASE_DIR / "mnist_planted"
OUTPUT_CSV = BASE_DIR / "mnist_planted.csv"
KEY_CSV = BASE_DIR / "planted_errors_key_mnist.csv"

NUM_ERRORS = 25
SUFFIX = "_missing"
RANDOM_SEED = 42
DIGITS = list(range(10))


def main():
    rng = random.Random(RANDOM_SEED)

    with open(SOURCE_CSV, newline="", encoding="utf-8") as fh:
        rows = [{"file_name": r["file_name"], "annotation": int(r["annotation"])}
                for r in csv.DictReader(fh)]

    OUTPUT_DIR.mkdir(exist_ok=True)
    for r in rows:
        shutil.copyfile(SOURCE_DIR / r["file_name"], OUTPUT_DIR / r["file_name"])

    planted, key = [], []
    for r in sorted(rng.sample(rows, NUM_ERRORS), key=lambda r: r["file_name"]):
        src = Path(r["file_name"])
        file_name = f"{src.stem}{SUFFIX}{src.suffix}"
        wrong = rng.choice([d for d in DIGITS if d != r["annotation"]])
        shutil.copyfile(SOURCE_DIR / src, OUTPUT_DIR / file_name)
        planted.append({"file_name": file_name, "annotation": wrong})
        key.append({"file_name": file_name, "original_file": r["file_name"],
                    "original": r["annotation"], "corrupted": wrong})

    out_rows = sorted(rows + planted, key=lambda r: r["file_name"])
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["file_name", "annotation"])
        writer.writeheader()
        writer.writerows(out_rows)

    with open(KEY_CSV, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["file_name", "original_file", "original", "corrupted"]
        )
        writer.writeheader()
        writer.writerows(key)

    print(f"Wrote {len(out_rows)} images ({NUM_ERRORS} mislabelled copies) to {OUTPUT_DIR}")
    print(f"Wrote labels to {OUTPUT_CSV}")
    print(f"Wrote answer key to {KEY_CSV}")


if __name__ == "__main__":
    main()
