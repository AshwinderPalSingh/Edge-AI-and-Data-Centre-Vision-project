"""Training entry point for Project 2 (YOLOv8n object detection).

    python src/train.py --config configs/config.yaml
"""

import argparse
import json
import os
import shutil

import yaml
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    out_dir = cfg["output"]["dir"]
    run_name = cfg["output"]["run_name"]
    os.makedirs(out_dir, exist_ok=True)

    tcfg, acfg = cfg["train"], cfg["augment"]

    # close_mosaic must be shorter than the run, otherwise Ultralytics disables
    # mosaic from epoch 0 and silently drops the most useful augmentation.
    close_mosaic = acfg["close_mosaic"]
    if close_mosaic >= tcfg["epochs"]:
        close_mosaic = max(0, tcfg["epochs"] // 5)
        print(f"WARNING: close_mosaic ({acfg['close_mosaic']}) >= epochs "
              f"({tcfg['epochs']}); reduced to {close_mosaic}.")

    model = YOLO(cfg["model"]["weights"])

    model.train(
        data=cfg["data"]["yaml"],
        epochs=tcfg["epochs"],
        imgsz=cfg["model"]["image_size"],
        batch=tcfg["batch_size"],
        patience=tcfg["patience"],
        optimizer=tcfg["optimizer"],
        lr0=tcfg["lr0"],
        seed=tcfg["seed"],
        amp=tcfg["amp"],
        workers=tcfg["workers"],
        cache=tcfg["cache"],
        project=out_dir,
        name=run_name,
        exist_ok=True,
        plots=True,
        # augmentation
        hsv_h=acfg["hsv_h"], hsv_s=acfg["hsv_s"], hsv_v=acfg["hsv_v"],
        degrees=acfg["degrees"], translate=acfg["translate"], scale=acfg["scale"],
        fliplr=acfg["fliplr"], mosaic=acfg["mosaic"], close_mosaic=close_mosaic,
    )

    # Prefer the path Ultralytics reports, so this stays correct even if the
    # run directory was suffixed.
    weights_dir = os.path.join(out_dir, run_name, "weights")
    best = str(getattr(getattr(model, "trainer", None), "best", "") or "")
    if not best or not os.path.exists(best):
        best = os.path.join(weights_dir, "best.pt")
    if not os.path.exists(best):
        # Very short runs can finish before a best.pt is written; last.pt is
        # then the only checkpoint available.
        last = os.path.join(weights_dir, "last.pt")
        if os.path.exists(last):
            print("best.pt not found; falling back to last.pt")
            best = last
        else:
            raise FileNotFoundError(f"No weights found in {weights_dir}")
    print(f"\nBest weights: {best}")

    # Validate the best checkpoint and record the headline metrics.
    metrics = YOLO(best).val(
        data=cfg["data"]["yaml"],
        imgsz=cfg["model"]["image_size"],
        conf=cfg["val"]["conf"],
        iou=cfg["val"]["iou"],
        project=out_dir,
        name=run_name + "_val",
        exist_ok=True,
    )

    summary = {
        "mAP50_95": float(metrics.box.map),
        "mAP50": float(metrics.box.map50),
        "mAP75": float(metrics.box.map75),
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
    }
    print("\nValidation summary:")
    for k, v in summary.items():
        print(f"  {k:<10} {v:.4f}")

    with open(os.path.join(out_dir, "val_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # Copy the best weights somewhere stable and easy to download.
    shutil.copy(best, os.path.join(out_dir, "best.pt"))
    print(f"Copied best weights to {os.path.join(out_dir, 'best.pt')}")


if __name__ == "__main__":
    main()
