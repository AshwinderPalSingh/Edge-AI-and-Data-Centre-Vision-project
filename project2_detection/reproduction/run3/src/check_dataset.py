"""Validate a YOLO-format dataset before training.

Catches the failures that otherwise show up as a silent mAP of zero:
missing label directories, out-of-range coordinates, unknown class ids,
and images without a matching label file.

    python src/check_dataset.py --data configs/data.yaml
"""

import argparse
import os
from collections import Counter

import yaml

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def labels_dir_for(images_dir):
    """Ultralytics convention: .../images/train -> .../labels/train"""
    parts = images_dir.rstrip("/").split(os.sep)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            return os.sep.join(parts)
    return images_dir + "_labels"


def check_split(root, rel, num_classes, split_name):
    images_dir = os.path.join(root, rel)
    if not os.path.isdir(images_dir):
        print(f"[{split_name}] MISSING image directory: {images_dir}")
        return None

    lbl_dir = labels_dir_for(images_dir)
    if not os.path.isdir(lbl_dir):
        print(f"[{split_name}] MISSING label directory: {lbl_dir}")
        return None

    images = [f for f in os.listdir(images_dir) if f.lower().endswith(IMG_EXT)]
    counts, problems = Counter(), []
    empty, missing, boxes = 0, 0, 0

    for img in images:
        lbl = os.path.join(lbl_dir, os.path.splitext(img)[0] + ".txt")
        if not os.path.exists(lbl):
            missing += 1
            continue

        with open(lbl) as f:
            lines = [ln.strip() for ln in f if ln.strip()]
        if not lines:
            empty += 1
            continue

        for lineno, line in enumerate(lines, 1):
            parts = line.split()
            if len(parts) != 5:
                problems.append(f"{lbl}:{lineno} expected 5 fields, got {len(parts)}")
                continue
            try:
                cid = int(float(parts[0]))
                vals = [float(v) for v in parts[1:]]
            except ValueError:
                problems.append(f"{lbl}:{lineno} non-numeric value")
                continue

            if not 0 <= cid < num_classes:
                problems.append(f"{lbl}:{lineno} class id {cid} outside 0..{num_classes-1}")
            if any(not 0.0 <= v <= 1.0 for v in vals):
                problems.append(f"{lbl}:{lineno} coordinates not normalised: {vals}")
            if vals[2] <= 0 or vals[3] <= 0:
                problems.append(f"{lbl}:{lineno} zero or negative width/height")

            counts[cid] += 1
            boxes += 1

    print(f"\n[{split_name}] {len(images)} images | {boxes} boxes")
    if missing:
        print(f"  {missing} images have NO label file")
    if empty:
        print(f"  {empty} label files are empty (treated as background)")
    if problems:
        print(f"  {len(problems)} malformed entries; first 10:")
        for p in problems[:10]:
            print(f"    {p}")
    else:
        print("  label format OK")
    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="configs/data.yaml")
    args = ap.parse_args()

    with open(args.data) as f:
        d = yaml.safe_load(f)

    root = d["path"]
    names = d["names"]
    if isinstance(names, list):
        names = {i: n for i, n in enumerate(names)}
    num_classes = len(names)

    print(f"Dataset root : {root}")
    print(f"Classes ({num_classes}): {list(names.values())}")
    if not os.path.isdir(root):
        print("\nERROR: dataset root does not exist. Fix 'path' in the data YAML.")
        return

    totals = Counter()
    for split in ("train", "val", "test"):
        if split in d and d[split]:
            counts = check_split(root, d[split], num_classes, split)
            if counts:
                totals.update(counts)

    print("\nBoxes per class (all splits):")
    for cid in sorted(names):
        n = totals.get(cid, 0)
        flag = "   <-- no examples" if n == 0 else ""
        print(f"  {cid:>3} {str(names[cid]):<20} {n:>8}{flag}")


if __name__ == "__main__":
    main()
