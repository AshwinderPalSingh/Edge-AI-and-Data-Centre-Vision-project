"""Jetson inference for the classifier.

Runs on ONNX Runtime by default; uses TensorRT when --engine is given.
Nothing here needs the training code or the config file - only the exported
classifier.onnx (or .engine) and classifier_meta.json.

    python3 infer_jetson.py --onnx classifier.onnx --meta classifier_meta.json --source 0
    python3 infer_jetson.py --engine classifier.engine --meta classifier_meta.json --source img.jpg
"""

import argparse
import json
import time

import cv2
import numpy as np


def preprocess(frame_bgr, size, mean, std):
    """BGR uint8 HWC -> normalised float32 NCHW, matching torchvision eval transforms."""
    h, w = frame_bgr.shape[:2]
    scale = int(size * 1.14) / min(h, w)
    resized = cv2.resize(frame_bgr, (int(round(w * scale)), int(round(h * scale))),
                         interpolation=cv2.INTER_LINEAR)

    rh, rw = resized.shape[:2]
    top, left = (rh - size) // 2, (rw - size) // 2
    cropped = resized[top:top + size, left:left + size]

    rgb = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    normed = (rgb - np.array(mean, np.float32)) / np.array(std, np.float32)
    return np.ascontiguousarray(normed.transpose(2, 0, 1)[None])


def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


class OnnxBackend:
    def __init__(self, path):
        import onnxruntime as ort
        providers = [p for p in ("TensorrtExecutionProvider", "CUDAExecutionProvider",
                                 "CPUExecutionProvider")
                     if p in ort.get_available_providers()]
        self.sess = ort.InferenceSession(path, providers=providers)
        self.input_name = self.sess.get_inputs()[0].name
        print(f"ONNX Runtime providers: {self.sess.get_providers()}")

    def __call__(self, x):
        return self.sess.run(None, {self.input_name: x})[0]


class TensorRTBackend:
    """Minimal TensorRT runner for a static batch-1 engine (TensorRT >= 8.5 API)."""

    def __init__(self, engine_path):
        import pycuda.autoinit  # noqa: F401
        import pycuda.driver as cuda
        import tensorrt as trt

        self.cuda = cuda
        logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f, trt.Runtime(logger) as runtime:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(
                f"Failed to load {engine_path}. Engines are tied to the device and "
                "TensorRT version that built them; rebuild on this Jetson."
            )
        self.context = self.engine.create_execution_context()

        # Identify tensors by their I/O role rather than assuming index order.
        self.in_name = self.out_name = None
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.in_name = name
            else:
                self.out_name = name
        if self.in_name is None or self.out_name is None:
            raise RuntimeError("Engine must have exactly one input and one output tensor.")

        out_shape = tuple(self.engine.get_tensor_shape(self.out_name))
        out_dtype = trt.nptype(self.engine.get_tensor_dtype(self.out_name))
        in_dtype = trt.nptype(self.engine.get_tensor_dtype(self.in_name))
        self.in_dtype = in_dtype

        self.output = np.empty(out_shape, dtype=out_dtype)
        self.d_in = None
        self.d_out = cuda.mem_alloc(self.output.nbytes)
        self.stream = cuda.Stream()

    def __call__(self, x):
        x = np.ascontiguousarray(x, dtype=self.in_dtype)
        if self.d_in is None:
            self.d_in = self.cuda.mem_alloc(x.nbytes)

        self.cuda.memcpy_htod_async(self.d_in, x, self.stream)
        self.context.set_tensor_address(self.in_name, int(self.d_in))
        self.context.set_tensor_address(self.out_name, int(self.d_out))
        self.context.execute_async_v3(self.stream.handle)
        self.cuda.memcpy_dtoh_async(self.output, self.d_out, self.stream)
        self.stream.synchronize()
        return self.output.astype(np.float32, copy=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", help="Path to classifier.onnx")
    ap.add_argument("--engine", help="Path to a TensorRT .engine (takes priority)")
    ap.add_argument("--meta", default="classifier_meta.json")
    ap.add_argument("--source", default="0",
                    help="Camera index, video path, or image path")
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--no-display", action="store_true")
    args = ap.parse_args()

    if not args.onnx and not args.engine:
        ap.error("Provide --onnx or --engine")

    with open(args.meta) as f:
        meta = json.load(f)
    classes, size = meta["classes"], meta["image_size"]
    mean, std = meta["mean"], meta["std"]

    backend = TensorRTBackend(args.engine) if args.engine else OnnxBackend(args.onnx)

    # Single image path.
    if args.source.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
        frame = cv2.imread(args.source)
        if frame is None:
            raise FileNotFoundError(args.source)
        probs = softmax(backend(preprocess(frame, size, mean, std))[0])
        for i in probs.argsort()[::-1][:args.topk]:
            print(f"{classes[i]:>30s}  {probs[i]:.4f}")
        return

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source {args.source}")

    fps_avg, n = 0.0, 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            t0 = time.time()
            probs = softmax(backend(preprocess(frame, size, mean, std))[0])
            dt = time.time() - t0

            n += 1
            fps_avg += (1.0 / max(dt, 1e-6) - fps_avg) / n  # running mean

            top = probs.argsort()[::-1][:args.topk]
            label = f"{classes[top[0]]} {probs[top[0]]:.2f}"
            cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 255, 0), 2)
            cv2.putText(frame, f"{1/max(dt,1e-6):.1f} FPS", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)

            if args.no_display:
                print(f"{label} | {1/max(dt,1e-6):.1f} FPS")
            else:
                cv2.imshow("Classifier", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print(f"Average inference FPS: {fps_avg:.1f} over {n} frames")


if __name__ == "__main__":
    main()
