"""
Build a clean 500-image subset of COCO 2017 val with its ground truth.

    <coco-dir>/raw/instances_val2017.json   official val annotations (untouched)
    <coco-dir>/validation/data/             the 5000 val images (plus planted copies, ignored)
        -> coco500/                         500 images, original COCO file names
        -> coco500_ground_truth.json        COCO json for exactly those images

The labels come from raw/instances_val2017.json, not validation/labels.json, which has
been edited by earlier planting runs. Image and annotation ids, iscrowd, segmentation
and all 80 categories are kept as in COCO, so every file traces back to the source.

    python make_coco500.py
    python make_coco500.py --coco-dir /mnt/c/Users/Gabriel/fiftyone/coco-2017 --overwrite
"""

import argparse
import json
import random
import shutil
from pathlib import Path

from PIL import Image

# Paths relative to this script
BASE_DIR = Path(__file__).resolve().parent
COCO_DIR = Path("/mnt/c/Users/Gabriel/fiftyone/coco-2017")
OUTPUT_DIR = BASE_DIR / "coco500"
OUTPUT_GT = BASE_DIR / "coco500_ground_truth.json"

NUM_IMAGES = 500
RANDOM_SEED = 42


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--coco-dir", type=Path, default=COCO_DIR)
    ap.add_argument("-n", type=int, default=NUM_IMAGES)
    ap.add_argument("--seed", type=int, default=RANDOM_SEED)
    ap.add_argument("--overwrite", action="store_true", help="clear a non-empty coco500/ first")
    args = ap.parse_args()

    coco = json.loads((args.coco_dir / "raw" / "instances_val2017.json").read_text())
    image_dir = args.coco_dir / "validation" / "data"
    on_disk = [img for img in coco["images"] if (image_dir / img["file_name"]).is_file()]
    if len(on_disk) < len(coco["images"]):
        print(f"Note: {len(coco['images']) - len(on_disk)} val images not found in {image_dir}")

    rng = random.Random(args.seed)
    images = sorted(rng.sample(on_disk, args.n), key=lambda img: img["file_name"])
    ids = {img["id"] for img in images}
    annotations = [a for a in coco["annotations"] if a["image_id"] in ids]

    if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):
        if not args.overwrite:
            raise FileExistsError(f"{OUTPUT_DIR} is not empty (pass --overwrite to clear it)")
        shutil.rmtree(OUTPUT_DIR)
    OUTPUT_DIR.mkdir(exist_ok=True)
    for img in images:
        src = image_dir / img["file_name"]
        with Image.open(src) as im:   # the json's sizes must match the file
            if im.size != (img["width"], img["height"]):
                raise ValueError(f"{src}: {im.size} on disk, {img['width']}x{img['height']} in the json")
        shutil.copy2(src, OUTPUT_DIR / img["file_name"])

    OUTPUT_GT.write_text(json.dumps({
        "info": {**coco.get("info", {}),
                 "description": f"COCO 2017 val, {args.n} images sampled with seed {args.seed}"},
        "licenses": coco.get("licenses", []),
        "images": images,
        "annotations": annotations,
        "categories": coco["categories"],
    }))

    used = {a["category_id"] for a in annotations}
    n_crowd = sum(a.get("iscrowd", 0) for a in annotations)
    n_empty = len(ids - {a["image_id"] for a in annotations})
    print(f"Wrote {len(images)} images to {OUTPUT_DIR}")
    print(f"Wrote {OUTPUT_GT.name}: {len(annotations)} boxes ({n_crowd} crowd), "
          f"{len(used)} of {len(coco['categories'])} classes present, {n_empty} images with no boxes")


if __name__ == "__main__":
    main()
