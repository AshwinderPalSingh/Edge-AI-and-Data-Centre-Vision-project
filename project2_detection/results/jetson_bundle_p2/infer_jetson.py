"""Jetson inference for the YOLOv8n detector.

Self-contained: letterbox preprocessing and NMS are implemented here, so the
exported graph needs no Ultralytics runtime on the device.

    python3 infer_jetson.py --onnx detector.onnx --meta detector_meta.json --source 0
    python3 infer_jetson.py --engine detector.engine --meta detector_meta.json --source clip.mp4
"""

import argparse
import json
import time

import cv2
import numpy as np


def letterbox(img, new_size, color=(114, 114, 114)):
    """Resize preserving aspect ratio and pad to a square. Returns (img, ratio, (dw, dh))."""
    h, w = img.shape[:2]
    r = min(new_size / h, new_size / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)

    dw, dh = (new_size - nw) / 2, (new_size - nh) / 2
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right,
                                cv2.BORDER_CONSTANT, value=color)
    return padded, r, (left, top)


def preprocess(frame_bgr, size):
    padded, r, pad = letterbox(frame_bgr, size)
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None]), r, pad


def nms(boxes, scores, iou_thres):
    """Pure-numpy NMS on xyxy boxes. Returns kept indices."""
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break

        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_thres]

    return np.array(keep, dtype=int)


def postprocess(output, ratio, pad, orig_shape, conf_thres, iou_thres, num_classes):
    """YOLOv8 raw output (1, 4+nc, anchors) -> list of (x1,y1,x2,y2,score,class_id)."""
    pred = output[0]                       # (4+nc, anchors)

    # Orient to (anchors, 4+nc). Decide from the known channel count rather than
    # by comparing dimension sizes, which guesses wrongly when the anchor count
    # is small (e.g. in tests or at very low input resolutions).
    ch = 4 + num_classes
    if pred.shape[0] == ch:
        pred = pred.transpose(1, 0)        # (ch, anchors) -> (anchors, ch)
    elif pred.shape[1] != ch:
        raise ValueError(
            f"Unexpected model output {output.shape}: neither dimension matches "
            f"4 + num_classes = {ch}. Check that num_classes matches the model."
        )

    boxes_xywh = pred[:, :4]
    class_scores = pred[:, 4:4 + num_classes]

    scores = class_scores.max(axis=1)
    class_ids = class_scores.argmax(axis=1)

    mask = scores > conf_thres
    if not mask.any():
        return []
    boxes_xywh, scores, class_ids = boxes_xywh[mask], scores[mask], class_ids[mask]

    # xywh (letterboxed pixels) -> xyxy, then undo padding and scaling.
    cx, cy, w, h = boxes_xywh.T
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    boxes[:, [0, 2]] -= pad[0]
    boxes[:, [1, 3]] -= pad[1]
    boxes /= ratio

    oh, ow = orig_shape[:2]
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, ow)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, oh)

    results = []
    for cid in np.unique(class_ids):       # class-wise NMS
        idx = np.where(class_ids == cid)[0]
        for k in nms(boxes[idx], scores[idx], iou_thres):
            j = idx[k]
            results.append((*boxes[j].tolist(), float(scores[j]), int(cid)))
    return results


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


def draw(frame, detections, classes):
    for x1, y1, x2, y2, score, cid in detections:
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        colour = ((37 * (cid + 1)) % 255, (17 * (cid + 3)) % 255, (29 * (cid + 5)) % 255)
        cv2.rectangle(frame, p1, p2, colour, 2)
        label = f"{classes[cid]} {score:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (p1[0], p1[1] - th - 6), (p1[0] + tw + 2, p1[1]), colour, -1)
        cv2.putText(frame, label, (p1[0] + 1, p1[1] - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", help="Path to detector.onnx")
    ap.add_argument("--engine", help="Path to a TensorRT .engine (takes priority)")
    ap.add_argument("--meta", default="detector_meta.json")
    ap.add_argument("--source", default="0", help="Camera index, video path, or image path")
    ap.add_argument("--conf", type=float, default=None)
    ap.add_argument("--iou", type=float, default=None)
    ap.add_argument("--no-display", action="store_true")
    ap.add_argument("--save", help="Optional output video path")
    args = ap.parse_args()

    if not args.onnx and not args.engine:
        ap.error("Provide --onnx or --engine")

    with open(args.meta) as f:
        meta = json.load(f)
    classes = meta["classes"]
    size = meta["image_size"]
    conf_thres = args.conf if args.conf is not None else meta["conf"]
    iou_thres = args.iou if args.iou is not None else meta["iou"]
    nc = len(classes)

    backend = TensorRTBackend(args.engine) if args.engine else OnnxBackend(args.onnx)

    # Single image path.
    if args.source.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
        frame = cv2.imread(args.source)
        if frame is None:
            raise FileNotFoundError(args.source)
        blob, r, pad = preprocess(frame, size)
        dets = postprocess(backend(blob), r, pad, frame.shape, conf_thres, iou_thres, nc)
        for x1, y1, x2, y2, s, cid in dets:
            print(f"{classes[cid]:>20s} {s:.3f}  [{x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f}]")
        cv2.imwrite("prediction.jpg", draw(frame, dets, classes))
        print(f"{len(dets)} detections -> prediction.jpg")
        return

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source {args.source}")

    writer = None
    if args.save:
        fps_out = cap.get(cv2.CAP_PROP_FPS) or 30
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), fps_out, (w, h))

    fps_avg, n = 0.0, 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            t0 = time.time()
            blob, r, pad = preprocess(frame, size)
            dets = postprocess(backend(blob), r, pad, frame.shape, conf_thres, iou_thres, nc)
            dt = time.time() - t0

            n += 1
            fps_avg += (1.0 / max(dt, 1e-6) - fps_avg) / n

            frame = draw(frame, dets, classes)
            cv2.putText(frame, f"{1/max(dt,1e-6):.1f} FPS  {len(dets)} obj", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)

            if writer:
                writer.write(frame)
            if args.no_display:
                print(f"{len(dets)} detections | {1/max(dt,1e-6):.1f} FPS")
            else:
                cv2.imshow("Detector", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
        print(f"Average end-to-end FPS: {fps_avg:.1f} over {n} frames")


if __name__ == "__main__":
    main()
