# Jetson Deployment — Project 1 (Classifier)

This folder is self-contained. Nothing from the training code is needed on the device.

## Files

| File | Purpose |
|---|---|
| `classifier.onnx` | The exported model |
| `classifier_meta.json` | Class names, input size, normalisation constants |
| `infer_jetson.py` | Inference script (ONNX Runtime or TensorRT) |
| `best_model.pt` | PyTorch checkpoint (backup; not needed for deployment) |

## 1. Prerequisites

JetPack ships CUDA, cuDNN and TensorRT. Install the Python pieces:

```bash
sudo apt-get update
sudo apt-get install -y python3-pip libopenblas-base libopenmpi-dev
pip3 install numpy
sudo apt-get install -y python3-opencv      # prefer the apt build on Jetson
```

Verify TensorRT is present:

```bash
python3 -c "import tensorrt; print(tensorrt.__version__)"
```

## 2. Quick check with ONNX Runtime

The fastest way to confirm the model works before optimising:

```bash
pip3 install onnxruntime          # CPU build; fine for a first check
python3 infer_jetson.py --onnx classifier.onnx --meta classifier_meta.json --source test.jpg
```

Expect the top-k class probabilities to print. If the predictions look right, continue.

> For GPU acceleration under ONNX Runtime you need the **Jetson-specific**
> `onnxruntime-gpu` wheel from NVIDIA — the PyPI build is x86-only.
> TensorRT (below) is the better path regardless.

## 3. Build a TensorRT engine (recommended)

`trtexec` ships with JetPack, usually at `/usr/src/tensorrt/bin/trtexec`.

**FP16 — the sensible default.** Roughly 2× faster than FP32 with no
practically meaningful accuracy loss:

```bash
/usr/src/tensorrt/bin/trtexec \
    --onnx=classifier.onnx \
    --saveEngine=classifier.engine \
    --fp16 \
    --workspace=2048
```

**INT8 — only if you need more speed.** This requires calibration data and
*will* cost some accuracy; always re-measure before trusting it:

```bash
/usr/src/tensorrt/bin/trtexec \
    --onnx=classifier.onnx \
    --saveEngine=classifier_int8.engine \
    --int8 --fp16 \
    --workspace=2048
```

> Engines are **not portable**. One built on a Nano will not load on an Orin, and
> an engine is tied to the TensorRT version that built it. Always build on the
> device you deploy to.

## 4. Run with TensorRT

```bash
pip3 install pycuda

# live camera
python3 infer_jetson.py --engine classifier.engine --meta classifier_meta.json --source 0

# single image
python3 infer_jetson.py --engine classifier.engine --meta classifier_meta.json --source test.jpg

# headless (no display attached)
python3 infer_jetson.py --engine classifier.engine --meta classifier_meta.json --source 0 --no-display
```

## 5. Getting the most out of the device

Lock the board to maximum clocks before benchmarking, or your numbers will be
inconsistent:

```bash
sudo nvpmodel -m 0     # max power mode
sudo jetson_clocks     # lock clocks to maximum
```

Monitor utilisation and thermals while running:

```bash
sudo pip3 install jetson-stats
jtop
```

## 6. A CSI camera needs a GStreamer pipeline

`cv2.VideoCapture(0)` works for USB webcams. A CSI ribbon camera does not —
replace the capture line in `infer_jetson.py` with:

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
| `Could not open source 0` | Wrong camera index, or a CSI camera — see §6. Check with `ls /dev/video*`. |
| Engine fails to load | Built with a different TensorRT version or on another device. Rebuild on this device. |
| Out of memory during build | Lower `--workspace`, and close other applications. |
| Predictions are wrong / random | Preprocessing mismatch. The script must use the mean/std from `classifier_meta.json`. |
| Very low FPS | Run `sudo jetson_clocks`; confirm you passed `--engine`, not `--onnx` on CPU. |
