"""Export the trained YOLOv8n detector to ONNX for Jetson / TensorRT.

    python src/export_onnx.py --config configs/config.yaml
"""

import argparse
import json
import os
import shutil

import yaml
from ultralytics import YOLO

from project2_detection.results2.code_p2.src.common import find_weights


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--opset", type=int, default=13)
    ap.add_argument("--no-simplify", dest="simplify", action="store_false",
                    help="Skip onnx-simplifier (it is ON by default; recommended for TensorRT)")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    out_dir = cfg["output"]["dir"]
    imgsz = cfg["model"]["image_size"]

    weights = find_weights(cfg)

    model = YOLO(weights)

    # NOTE: NMS is intentionally NOT baked into the graph. The Jetson script
    # runs NMS itself, which keeps the ONNX graph simple and portable and lets
    # the thresholds be changed at deployment time without re-exporting.
    onnx_path = model.export(
        format="onnx",
        imgsz=imgsz,
        opset=args.opset,
        simplify=args.simplify,
        dynamic=False,   # static shapes give the fastest TensorRT engine
        nms=False,
    )
    print(f"Exported: {onnx_path}")

    target = os.path.join(out_dir, "detector.onnx")
    shutil.copy(onnx_path, target)

    names = model.names
    meta = {
        "classes": [names[i] for i in sorted(names)],
        "image_size": imgsz,
        "conf": cfg["deploy"]["conf"],
        "iou": cfg["deploy"]["iou"],
        # YOLOv8 output is (1, 4 + num_classes, num_anchors); boxes are
        # cx,cy,w,h in PIXELS of the letterboxed input, not normalised.
        "output_layout": "1 x (4 + nc) x anchors, xywh in input pixels",
    }
    with open(os.path.join(out_dir, "detector_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"Copied to {target}")
    print(f"Classes: {meta['classes']}")


if __name__ == "__main__":
    main()
