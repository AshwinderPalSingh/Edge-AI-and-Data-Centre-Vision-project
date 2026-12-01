"""Evaluate the trained detector: per-class mAP, curves, latency, sample predictions.

    python src/evaluate.py --config configs/config.yaml --split val
"""

import argparse
import glob
import json
import os
import time

import numpy as np
import torch
import yaml
from ultralytics import YOLO

from project2_detection.results2.code_p2.src.common import find_weights


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--samples", type=int, default=12,
                    help="Number of annotated sample images to save")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    out_dir = cfg["output"]["dir"]
    imgsz = cfg["model"]["image_size"]
    weights = find_weights(cfg)

    # Fall back to val if the dataset defines no test split, otherwise
    # Ultralytics raises when asked for a split that is not declared.
    with open(cfg["data"]["yaml"]) as f:
        _dcfg = yaml.safe_load(f)
    split = args.split
    if split == "test" and not _dcfg.get("test"):
        print("No test split declared in the data YAML; evaluating on val instead.")
        split = "val"

    model = YOLO(weights)

    metrics = model.val(
        data=cfg["data"]["yaml"],
        imgsz=imgsz,
        split=split,
        conf=cfg["val"]["conf"],
        iou=cfg["val"]["iou"],
        project=out_dir,
        name=f"eval_{split}",
        exist_ok=True,
        plots=True,
    )

    names = model.names
    per_class = {}
    for i, cid in enumerate(metrics.box.ap_class_index):
        per_class[names[int(cid)]] = {
            "AP50": float(metrics.box.ap50[i]),
            "AP50_95": float(metrics.box.ap[i]),
            "precision": float(metrics.box.p[i]),
            "recall": float(metrics.box.r[i]),
        }

    print("\nPer-class results:")
    print(f"{'class':<20}{'AP50':>10}{'AP50-95':>10}{'P':>10}{'R':>10}")
    for cname, m in per_class.items():
        print(f"{cname:<20}{m['AP50']:>10.4f}{m['AP50_95']:>10.4f}"
              f"{m['precision']:>10.4f}{m['recall']:>10.4f}")

    # Latency on a single image, the number that matters for deployment.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Use the deployment confidence so NMS cost reflects real use, not the
    # flood of spurious low-score boxes that random noise produces.
    dummy = np.random.randint(0, 255, (imgsz, imgsz, 3), dtype=np.uint8)
    bench_kw = dict(imgsz=imgsz, device=device, conf=cfg["deploy"]["conf"], verbose=False)
    for _ in range(10):
        model.predict(dummy, **bench_kw)
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    runs = 50
    for _ in range(runs):
        model.predict(dummy, **bench_kw)
    if device == "cuda":
        torch.cuda.synchronize()
    ms = (time.time() - t0) / runs * 1000

    summary = {
        "split": split,
        "mAP50_95": float(metrics.box.map),
        "mAP50": float(metrics.box.map50),
        "mAP75": float(metrics.box.map75),
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "per_class": per_class,
        "latency_ms": ms,
        "fps": 1000.0 / ms,
        "device": device,
    }
    print(f"\nmAP50 {summary['mAP50']:.4f} | mAP50-95 {summary['mAP50_95']:.4f}")
    print(f"Latency {ms:.2f} ms/image ({summary['fps']:.1f} FPS) on {device}")

    with open(os.path.join(out_dir, f"eval_summary_{split}.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # Save a handful of annotated predictions for the report.
    with open(cfg["data"]["yaml"]) as f:
        dcfg = yaml.safe_load(f)
    split_rel = dcfg.get(split) or dcfg["val"]
    img_dir = os.path.join(dcfg["path"], split_rel)
    exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    images = [f for f in sorted(glob.glob(os.path.join(img_dir, "*")))
              if f.lower().endswith(exts)][:args.samples]

    if images:
        model.predict(images, imgsz=imgsz, conf=cfg["deploy"]["conf"],
                      iou=cfg["deploy"]["iou"], save=True, project=out_dir,
                      name=f"samples_{split}", exist_ok=True, verbose=False)
        print(f"Sample predictions saved to {out_dir}/samples_{split}")


if __name__ == "__main__":
    main()
