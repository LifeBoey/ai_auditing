"""
Download MNIST and build a 500-image subset with a label CSV.

    MNIST test split (downloaded to mnist_download/)
        -> mnist_500/        500 PNGs, 50 per digit, named mnist_test_<index>.png
        -> mnist_500.csv     (file_name,annotation)

<index> is the image's position in the MNIST test split, so every file can be
traced back to the source dataset.

    python make_mnist500.py
"""

import csv
import random
from pathlib import Path

from torchvision.datasets import MNIST

# Paths relative to this script
BASE_DIR = Path(__file__).resolve().parent
DOWNLOAD_DIR = BASE_DIR / "mnist_download"
OUTPUT_DIR = BASE_DIR / "mnist_500"
OUTPUT_CSV = BASE_DIR / "mnist_500.csv"

NUM_IMAGES = 500
RANDOM_SEED = 42


def main():
    dataset = MNIST(root=DOWNLOAD_DIR, train=False, download=True)
    rng = random.Random(RANDOM_SEED)

    # Equal count per digit so every class is represented.
    by_label = {}
    for idx, label in enumerate(dataset.targets.tolist()):
        by_label.setdefault(label, []).append(idx)
    per_class = NUM_IMAGES // len(by_label)
    picked = sorted(i for idxs in by_label.values() for i in rng.sample(idxs, per_class))

    OUTPUT_DIR.mkdir(exist_ok=True)
    rows = []
    for idx in picked:
        image, label = dataset[idx]
        file_name = f"mnist_test_{idx:05d}.png"
        image.save(OUTPUT_DIR / file_name)
        rows.append({"file_name": file_name, "annotation": label})

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["file_name", "annotation"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} images ({per_class} per digit) to {OUTPUT_DIR}")
    print(f"Wrote labels to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
