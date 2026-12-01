# Jetson Deployment — Project 2 (YOLOv8n Detector)

This folder is self-contained. **Ultralytics is not needed on the device** —
preprocessing and NMS are implemented directly in `infer_jetson.py`.

## Files

| File | Purpose |
|---|---|
| `detector.onnx` | The exported model |
| `detector_meta.json` | Class names, input size, default thresholds |
| `infer_jetson.py` | Inference script with letterbox + NMS built in |
| `best.pt` | Ultralytics checkpoint (backup; not needed for deployment) |

## 1. Prerequisites

JetPack ships CUDA, cuDNN and TensorRT. Install the Python pieces:

```bash
sudo apt-get update
sudo apt-get install -y python3-pip python3-opencv
pip3 install numpy
```

Verify TensorRT:

```bash
python3 -c "import tensorrt; print(tensorrt.__version__)"
```

## 2. Quick check with ONNX Runtime

```bash
pip3 install onnxruntime
python3 infer_jetson.py --onnx detector.onnx --meta detector_meta.json --source test.jpg
```

This writes `prediction.jpg` with boxes drawn. Confirm the boxes land on the right
objects before optimising — if they are offset or the wrong size, the letterbox
parameters are wrong and TensorRT will not fix that.

## 3. Build a TensorRT engine (recommended)

**FP16 — the sensible default:**

```bash
/usr/src/tensorrt/bin/trtexec \
    --onnx=detector.onnx \
    --saveEngine=detector.engine \
    --fp16 \
    --workspace=4096
```

Detection is heavier than classification, so the speedup from FP16 matters more here.
Expect the build to take several minutes on a Nano.

**INT8** requires a calibration set and costs mAP — measure before trusting it:

```bash
/usr/src/tensorrt/bin/trtexec \
    --onnx=detector.onnx \
    --saveEngine=detector_int8.engine \
    --int8 --fp16 \
    --workspace=4096
```

> Engines are **not portable** across devices or TensorRT versions.
> Always build on the device you deploy to.

## 4. Run with TensorRT

```bash
pip3 install pycuda

# live camera
python3 infer_jetson.py --engine detector.engine --meta detector_meta.json --source 0

# video file, saving the annotated result
python3 infer_jetson.py --engine detector.engine --meta detector_meta.json \
        --source clip.mp4 --save out.mp4

# headless
python3 infer_jetson.py --engine detector.engine --meta detector_meta.json \
        --source 0 --no-display
```

### Tuning thresholds without re-exporting

Because NMS runs on the host side, thresholds are runtime flags:

```bash
# fewer false positives
python3 infer_jetson.py --engine detector.engine --meta detector_meta.json \
        --source 0 --conf 0.45

# catch more objects, at the cost of more false positives
python3 infer_jetson.py --engine detector.engine --meta detector_meta.json \
        --source 0 --conf 0.15
```

## 5. Getting the most out of the device

```bash
sudo nvpmodel -m 0     # max power mode
sudo jetson_clocks     # lock clocks to maximum
sudo pip3 install jetson-stats && jtop   # monitor
```

If the frame rate is still short of your target:

1. **Drop the input size.** Re-export at 416 or 320 instead of 640. This is by far
   the largest lever — cost scales roughly with the square of the input size.
2. **Confirm FP16 is actually in use** (the `--fp16` flag was passed at build time).
3. **Check preprocessing is not the bottleneck.** On a Nano, the resize and colour
   conversion can rival inference; `jtop` showing low GPU utilisation points to this.

## 6. A CSI camera needs a GStreamer pipeline

USB webcams work with `--source 0`. For a CSI ribbon camera, replace the capture
line in `infer_jetson.py`:

```python
pipeline = (
    "nvarguscamerasrc ! video/x-raw(memory:NVMM), width=1280, height=720, "
    "framerate=30/1 ! nvvidconv ! video/x-raw, format=BGRx ! videoconvert ! "
    "video/x-raw, format=BGR ! appsink drop=1"
)
cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
```

## 7. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| No detections at all | Confidence threshold too high — try `--conf 0.1`. If still nothing, the class count in the meta file does not match the model. |
| Boxes offset or wrong size | Letterbox mismatch. The image must be resized preserving aspect ratio and padded, not stretched. |
| Too many overlapping boxes | Raise `--iou` (stricter NMS) or `--conf`. |
| Engine fails to load | Built with another TensorRT version or on another device. Rebuild here. |
| Out of memory during build | Lower `--workspace` to 2048 or 1024. |
| Low FPS | `sudo jetson_clocks`; use `--engine` not `--onnx`; reduce input size (§5). |
