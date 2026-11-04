"""
Audit image-classification labels: every model x every noisy-label method votes, and the votes
become one flag per image (label wrong / not wrong).

    --labels  CSV (file_name,<label column>)     --images-dir  folder with those files
    --models  one or more classifiers (TorchScript or a whole pickled nn.Module); each takes
              (N, C, H, W) images in [0, 1] and returns (N, num_classes) logits, class i = label i

The seven methods are those of noisy_label_algorithm (noisy_labels.py), run on frozen models.
Each gives a score (HIGHER = MORE SUSPICIOUS) and its own yes/no flag:

    wrong_prediction  the model's prediction != label
    label_update      the prediction averaged over --passes augmented passes != label
    loss              mean cross-entropy over the passes; flag: p(label) below chance (CE > ln K)
    aum               area under the margin (label logit - largest other logit, averaged over
                      the passes); flag: AUM < 0, another class wins on average
    fine              FINE: alignment of the logits with the top singular vector of the label's
                      class; flag: another class's vector aligns better
    cleanlab          cleanlab.find_label_issues on the softmax; flag: cleanlab's verdict
    deep_knn          share of the --k nearest neighbours (logit space, excluding the image
                      itself) with the same label; flag: share < 0.5

--thres PCT swaps the own rules of loss, aum, fine and deep_knn for the plugin's behaviour:
flag the PCT%% most suspicious images, whatever the data looks like.

Combining: each (model, method) pair is one vote; an image is flagged when the share of votes
that flag it reaches --vote-threshold (default 0.5, a majority). suggested_label is the class
of the models' averaged probabilities.

Writes into --out-dir (default audit_imclass_<labels name>):
    flags.csv          one row per image: label, suggested_label, votes per method, flagged
    flagged.csv        just the flagged images, most votes first
    method_scores.csv  one row per image x model x method: score, flagged
    summary.json       settings, per-model accuracy against the labels, flag counts
    evaluation.csv     with --evaluate-planted only: precision / recall per model x method,
                       per method and for the final flag, treating *_wrong / *_missing as planted

Usage:
    python run_audit_imclass.py --labels ../DATA/mnist_500.csv --images-dir ../DATA/mnist_500 \\
        --models ../DATA/weights/mnist/mnist_mlp.pt,../DATA/weights/mnist/mnist_cnn.pt --channels 1
    python run_audit_imclass.py ... --evaluate-planted     # test sets with planted errors
    python run_audit_imclass.py ... --thres 20             # the plugin's top-20%% rule
"""

import argparse
import csv
import json
import math
import os
import warnings
import zlib

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.special import softmax
from sklearn.neighbors import NearestNeighbors

METHODS = ("wrong_prediction", "label_update", "loss", "aum", "fine", "cleanlab", "deep_knn")
PERCENTILE_METHODS = ("loss", "aum", "fine", "deep_knn")  # the ones --thres applies to
PLANTED_SUFFIXES = ("_wrong", "_missing")


# ---------------------------------------------------------------- inputs

def load_labels(path, label_column, class_names):
    """(file names, int labels, class names) from a file_name,<label> CSV."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows or label_column not in rows[0]:
        raise SystemExit(f"{path} has no '{label_column}' column (see --label-column)")
    raw = [r[label_column].strip() for r in rows]
    if class_names:
        index = {c: i for i, c in enumerate(class_names)}
        unknown = sorted(set(raw) - set(index))
        if unknown:
            raise SystemExit(f"labels not in --class-names: {', '.join(unknown[:10])}")
        labels = [index[v] for v in raw]
    else:
        try:
            labels = [int(v) for v in raw]
        except ValueError:
            raise SystemExit("labels aren't class indices; give --class-names in the models' output order")
        class_names = [str(i) for i in range(max(labels) + 1)]
    return [r["file_name"] for r in rows], np.array(labels), class_names


def load_images(images_dir, file_names, channels, size):
    """(N, C, H, W) float tensor in [0, 1]."""
    mode = "L" if channels == 1 else "RGB"
    arrays = []
    for name in file_names:
        image = Image.open(os.path.join(images_dir, name)).convert(mode)
        if size and image.size != (size[1], size[0]):
            image = image.resize((size[1], size[0]), Image.BILINEAR)
        a = np.asarray(image, dtype=np.float32) / 255.0
        arrays.append(a[None] if a.ndim == 2 else a.transpose(2, 0, 1))
    shapes = {a.shape for a in arrays}
    if len(shapes) > 1:
        raise SystemExit(f"images differ in size ({sorted(shapes)[:3]}...); give --image-size")
    return torch.from_numpy(np.stack(arrays))


def load_model(path, device):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        try:
            model = torch.jit.load(path, map_location=device)
        except RuntimeError:  # not TorchScript: a whole pickled nn.Module
            model = torch.load(path, map_location=device, weights_only=False)
    return model.eval()


# ---------------------------------------------------------------- inference

def augmentation_draws(images, passes, seed):
    """(passes, N, 3) uniform [-1, 1] draws, seeded by each image's pixels: an image gets the same
    augmentations in any dataset and in any position, and identical images get identical ones."""
    draws = [np.random.default_rng([seed, zlib.crc32(im.numpy().tobytes())]).uniform(-1, 1, (passes, 3))
             for im in images]
    return torch.from_numpy(np.stack(draws, 1)).float()


def augment(images, draws, shift, rotate):
    """Shift (fraction of the size) and rotate (degrees) each image by its draws (N, 3)."""
    angle = draws[:, 0] * math.radians(rotate)
    tx, ty = draws[:, 1] * shift * 2, draws[:, 2] * shift * 2  # affine_grid spans [-1, 1]
    cos, sin = torch.cos(angle), torch.sin(angle)
    theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, list(images.shape), align_corners=False)
    return F.grid_sample(images, grid, padding_mode="border", align_corners=False)


@torch.no_grad()
def logits_of(model, images, device, batch_size):
    return torch.cat([model(images[i:i + batch_size].to(device)).float().cpu()
                      for i in range(0, len(images), batch_size)]).numpy()


def run_model(model, images, args, device):
    """(plain logits (N, K), logits of each augmented pass (P, N, K); the plain pass is pass 0)."""
    draws = augmentation_draws(images, args.passes - 1, args.seed)
    plain = logits_of(model, images, device, args.batch_size)
    passes = [plain] + [logits_of(model, augment(images, d, args.shift, args.rotate), device, args.batch_size)
                        for d in draws]
    return plain, np.stack(passes)


# ---------------------------------------------------------------- the seven methods
# Each takes r (labels, idx, logits, passes, args) and returns (score: higher = more
# suspicious, the method's own flag).

def wrong_prediction(r):
    p = softmax(r["logits"], axis=1)
    return 1 - p[r["idx"], r["labels"]], p.argmax(1) != r["labels"]


def label_update(r):
    p = softmax(r["passes"], axis=2).mean(0)
    return 1 - p[r["idx"], r["labels"]], p.argmax(1) != r["labels"]


def loss(r):
    log_p = r["passes"] - np.logaddexp.reduce(r["passes"], axis=2, keepdims=True)
    ce = -log_p[:, r["idx"], r["labels"]].mean(0)
    return ce, ce > math.log(r["passes"].shape[2])


def aum(r):
    z = r["passes"]
    own = z[:, r["idx"], r["labels"]]
    other = z.copy()
    other[:, r["idx"], r["labels"]] = -np.inf
    margin = (own - other.max(2)).mean(0)
    return -margin, margin < 0


def fine(r):
    features, labels = r["logits"], r["labels"]
    unit = features / (np.linalg.norm(features, axis=1, keepdims=True) + 1e-12)
    classes = np.unique(labels)
    tops = np.stack([np.linalg.svd(features[labels == c], full_matrices=False)[2][0] for c in classes])
    align = np.abs(unit @ tops.T)  # (N, classes present): alignment with each class's top vector
    own = align[r["idx"], np.searchsorted(classes, labels)]
    return 1 - own, classes[align.argmax(1)] != labels


def cleanlab_method(r):
    from cleanlab.filter import find_label_issues
    from cleanlab.rank import get_label_quality_scores

    p = softmax(r["logits"], axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        issues = find_label_issues(r["labels"], p, n_jobs=1)
        quality = get_label_quality_scores(r["labels"], p)
    return 1 - quality, issues


def deep_knn(r):
    features, labels = r["logits"], r["labels"]
    k = min(r["args"].k, len(labels) - 1)
    neighbours = NearestNeighbors(n_neighbors=k + 1).fit(features).kneighbors(features, return_distance=False)
    agree = np.empty(len(labels))
    for i, row in enumerate(neighbours):
        others = [j for j in row if j != i][:k]  # the image itself, even when a duplicate ties with it
        agree[i] = np.mean(labels[others] == labels[i])
    return 1 - agree, agree < 0.5


METHOD_FN = {"wrong_prediction": wrong_prediction, "label_update": label_update, "loss": loss,
             "aum": aum, "fine": fine, "cleanlab": cleanlab_method, "deep_knn": deep_knn}


def run_method(method, r):
    score, flag = METHOD_FN[method](r)
    if r["args"].thres is not None and method in PERCENTILE_METHODS:
        n = int(round(len(score) * r["args"].thres / 100))
        flag = np.zeros(len(score), bool)
        flag[np.argsort(-score, kind="stable")[:n]] = True
    return np.asarray(score, float), np.asarray(flag, bool)


# ---------------------------------------------------------------- outputs

def detection_stats(flag, planted):
    tp = int((flag & planted).sum())
    n_flag, n_planted = int(flag.sum()), int(planted.sum())
    return {"flagged": n_flag, "caught": tp, "planted": n_planted,
            "precision": round(tp / n_flag, 4) if n_flag else 0.0,
            "recall": round(tp / n_planted, 4) if n_planted else 0.0}


def write_csv(path, rows, columns):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--images-dir", required=True)
    parser.add_argument("--models", required=True, help="comma-separated model files")
    parser.add_argument("--label-column", default="annotation")
    parser.add_argument("--class-names", default=None,
                        help="comma-separated, in the models' output order (only if labels aren't indices)")
    parser.add_argument("--channels", type=int, choices=(1, 3), default=3, help="1 = grayscale, 3 = RGB")
    parser.add_argument("--image-size", type=int, nargs=2, metavar=("H", "W"), default=None,
                        help="resize every image (default: keep their size)")
    parser.add_argument("--methods", default=",".join(METHODS), help=f"comma-separated, from {', '.join(METHODS)}")
    parser.add_argument("--passes", type=int, default=10,
                        help="passes for label_update / loss / aum: the plain image + randomly shifted and "
                             "rotated copies (1 = plain only)")
    parser.add_argument("--shift", type=float, default=0.07, help="largest shift, as a fraction of the size")
    parser.add_argument("--rotate", type=float, default=10, help="largest rotation in degrees")
    parser.add_argument("--k", type=int, default=10, help="neighbours for deep_knn")
    parser.add_argument("--thres", type=float, default=None,
                        help="flag the top PCT%% for loss / aum / fine / deep_knn instead of their own rule")
    parser.add_argument("--vote-threshold", type=float, default=0.5,
                        help="share of (model, method) votes that flags an image")
    parser.add_argument("--evaluate-planted", action="store_true",
                        help="test sets only: score detection of *_wrong / *_missing images")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    methods = args.methods.split(",")
    unknown = [m for m in methods if m not in METHOD_FN]
    if unknown:
        raise SystemExit(f"Unknown method(s) {', '.join(unknown)}; available: {', '.join(METHODS)}")
    model_paths = [p for p in args.models.split(",") if p]
    model_names = [os.path.splitext(os.path.basename(p))[0] for p in model_paths]
    if len(set(model_names)) < len(model_names):
        raise SystemExit("model file names must differ (they name the models in the outputs)")
    out_dir = args.out_dir or f"audit_imclass_{os.path.splitext(os.path.basename(args.labels))[0]}"
    os.makedirs(out_dir, exist_ok=True)

    file_names, labels, class_names = load_labels(
        args.labels, args.label_column, args.class_names.split(",") if args.class_names else None)
    images = load_images(args.images_dir, file_names, args.channels, args.image_size)
    planted = np.array([os.path.splitext(n)[0].endswith(PLANTED_SUFFIXES) for n in file_names])
    print(f"{len(file_names)} images {tuple(images.shape[1:])}, {len(class_names)} classes, "
          f"{len(model_paths)} models, methods {', '.join(methods)}")

    idx = np.arange(len(labels))
    flags, scores, mean_probs, accuracy = {}, {}, 0, {}
    for name, path in zip(model_names, model_paths):
        logits, passes = run_model(load_model(path, args.device), images, args, args.device)
        if logits.shape[1] < len(class_names):
            raise SystemExit(f"{path} outputs {logits.shape[1]} classes, the labels need {len(class_names)}")
        r = {"labels": labels, "idx": idx, "logits": logits, "passes": passes, "args": args}
        accuracy[name] = round(float((logits.argmax(1) == labels).mean()), 4)
        mean_probs = mean_probs + softmax(logits, axis=1) / len(model_paths)
        for method in methods:
            scores[name, method], flags[name, method] = run_method(method, r)
        print(f"  {name}: accuracy vs labels {accuracy[name]:.4f}; flagged "
              + ", ".join(f"{m} {flags[name, m].sum()}" for m in methods))

    votes = np.stack([flags[key] for key in flags]).sum(0)
    vote_share = votes / len(flags)
    final = vote_share >= args.vote_threshold
    suggested = mean_probs.argmax(1)

    rows = []
    for i, name in enumerate(file_names):
        row = {"file_name": name, "label": class_names[labels[i]],
               "suggested_label": class_names[suggested[i]],
               "suggested_prob": round(float(mean_probs[i, suggested[i]]), 4),
               "votes": int(votes[i]), "vote_share": round(float(vote_share[i]), 4)}
        row.update({f"v_{m}": int(sum(flags[n, m][i] for n in model_names)) for m in methods})
        row["flagged"] = bool(final[i])
        if args.evaluate_planted:
            row["planted"] = bool(planted[i])
        rows.append(row)
    columns = list(rows[0])
    write_csv(os.path.join(out_dir, "flags.csv"), rows, columns)
    write_csv(os.path.join(out_dir, "flagged.csv"),
              sorted((r for r in rows if r["flagged"]), key=lambda r: (-r["votes"], r["file_name"])), columns)
    write_csv(os.path.join(out_dir, "method_scores.csv"),
              [{"file_name": file_names[i], "model": n, "method": m,
                "score": round(float(scores[n, m][i]), 6), "flagged": bool(flags[n, m][i])}
               for i in range(len(file_names)) for n in model_names for m in methods],
              ["file_name", "model", "method", "score", "flagged"])

    summary = {"labels": args.labels, "images_dir": args.images_dir, "models": dict(zip(model_names, model_paths)),
               "methods": methods, "params": {k: getattr(args, k) for k in
                                              ("passes", "shift", "rotate", "k", "thres", "vote_threshold", "seed")},
               "images": len(file_names), "accuracy_vs_labels": accuracy,
               "flagged_per_model_method": {f"{n}/{m}": int(flags[n, m].sum()) for n, m in flags},
               "flagged": int(final.sum())}

    if args.evaluate_planted:
        evaluation = [{"model": n, "method": m, **detection_stats(flags[n, m], planted)} for n, m in flags]
        for m in methods:  # one method, its models voting by majority
            share = np.mean([flags[n, m] for n in model_names], axis=0)
            evaluation.append({"model": "majority", "method": m, **detection_stats(share >= 0.5, planted)})
        evaluation.append({"model": "all", "method": "final", **detection_stats(final, planted)})
        write_csv(os.path.join(out_dir, "evaluation.csv"), evaluation, list(evaluation[0]))
        summary["evaluation"] = evaluation[-1]
        missed = [file_names[i] for i in np.where(planted & ~final)[0]]
        summary["missed_planted"] = missed

    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nFlagged {final.sum()} of {len(file_names)} images "
          f"(vote share >= {args.vote_threshold} of {len(flags)} model x method votes)")
    if args.evaluate_planted:
        e = summary["evaluation"]
        print(f"Planted: caught {e['caught']} of {e['planted']}, precision {e['precision']:.3f}, "
              f"recall {e['recall']:.3f}" + (f"; missed {', '.join(missed)}" if missed else ""))
    print(f"Wrote {out_dir}/flags.csv, flagged.csv, method_scores.csv, summary.json"
          + (", evaluation.csv" if args.evaluate_planted else ""))


if __name__ == "__main__":
    main()
