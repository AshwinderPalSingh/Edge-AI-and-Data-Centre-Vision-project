"""Export the trained classifier to ONNX for Jetson / TensorRT deployment."""

import argparse
import json
import os

import numpy as np
import torch
import yaml

from model import build_model


def export_onnx(model, dummy, onnx_path, opset, dynamic_axes):
    """Export with whichever ONNX exporter this PyTorch build provides.

    PyTorch >= 2.9 defaults to a new dynamo-based exporter that needs the
    `onnxscript` package and opset >= 18. The older TorchScript exporter is the
    well-trodden path for TensorRT, so it is tried first; the dynamo exporter is
    the fallback for builds where the old one has been removed.
    """
    common = dict(input_names=["input"], output_names=["logits"],
                  dynamic_axes=dynamic_axes)

    # 1) TorchScript exporter (dynamo=False). On torch < 2.5 the kwarg does not
    #    exist, and the TorchScript exporter is the only one anyway.
    try:
        try:
            torch.onnx.export(model, dummy, onnx_path, opset_version=opset,
                              do_constant_folding=True, dynamo=False, **common)
        except TypeError as e:
            if "dynamo" not in str(e):
                raise
            torch.onnx.export(model, dummy, onnx_path, opset_version=opset,
                              do_constant_folding=True, **common)
        print("Exporter: TorchScript")
        return
    except Exception as e:  # noqa: BLE001 - we genuinely want to try the other path
        print(f"TorchScript exporter unavailable or failed ({type(e).__name__}: {e}); "
              "trying the dynamo exporter.")

    # 2) Dynamo exporter. Requires onnxscript; uses opset >= 18.
    try:
        import onnxscript  # noqa: F401
    except ImportError as e:
        raise ImportError(
            "The dynamo ONNX exporter needs the 'onnxscript' package: "
            "pip install onnxscript"
        ) from e
    torch.onnx.export(model, dummy, onnx_path, opset_version=max(opset, 18),
                      dynamo=True, **common)
    print("Exporter: dynamo")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--opset", type=int, default=17,
                    help="ONNX opset for the TorchScript exporter (17 is safe for TensorRT >= 8.5)")
    ap.add_argument("--dynamic-batch", action="store_true",
                    help="Allow variable batch size. Omit for a fixed batch of 1, "
                         "which gives the simplest and fastest TensorRT engine.")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    out_dir = cfg["output"]["dir"]
    ckpt_path = os.path.join(out_dir, "best_model.pt")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"No checkpoint at {ckpt_path}. Run src/train.py first.")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    class_names = ckpt["classes"]
    size = ckpt["image_size"]

    model, _ = build_model(ckpt["model_name"], len(class_names), pretrained=False,
                           dropout=ckpt.get("dropout", cfg["model"]["dropout"]))
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    dummy = torch.randn(1, 3, size, size)
    onnx_path = os.path.join(out_dir, "classifier.onnx")

    dynamic_axes = {"input": {0: "batch"}, "logits": {0: "batch"}} if args.dynamic_batch else None

    export_onnx(model, dummy, onnx_path, args.opset, dynamic_axes)
    print(f"Exported: {onnx_path}")

    # Sidecar metadata so the Jetson script needs no config file.
    meta = {
        "classes": class_names,
        "image_size": size,
        "model_name": ckpt["model_name"],
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
        "input_name": "input",
        "output_name": "logits",
    }
    with open(os.path.join(out_dir, "classifier_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    # Verify the ONNX graph reproduces the PyTorch output.
    try:
        import onnx
        import onnxruntime as ort

        onnx.checker.check_model(onnx.load(onnx_path))
        sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        onnx_out = sess.run(["logits"], {"input": dummy.numpy()})[0]
        with torch.no_grad():
            torch_out = model(dummy).numpy()
        diff = float(np.abs(onnx_out - torch_out).max())
        print(f"Max |ONNX - PyTorch| = {diff:.6f}")
        print("Parity OK" if diff < 1e-3 else "WARNING: outputs differ more than expected")
    except ImportError:
        print("onnx / onnxruntime not installed - skipped verification.")


if __name__ == "__main__":
    main()
