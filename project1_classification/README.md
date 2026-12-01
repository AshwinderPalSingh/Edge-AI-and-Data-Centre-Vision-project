# Real-Time Traffic Sign Classification using Transfer Learning on Edge Devices (MobileNetV3)

An end-to-end computer vision system for German traffic sign classification (GTSRB, 43 classes) using transfer learning with **MobileNetV3-Large**, optimized for real-time inference on edge computing platforms such as **NVIDIA Jetson**.

---

## Key Highlights & Performance

- **Validation Accuracy**: **99.98%** (5,880 / 5,881 correct predictions on validation split).
- **Macro & Weighted F1-Score**: **0.9999** macro / **0.9998** weighted.
- **Latency / Throughput**: **6.16 ms per frame (162.4 FPS)** on NVIDIA Tesla T4 GPU (~5× faster than standard 30 FPS video).
- **Model Footprint**: 4.26M parameters (~17 MB), ideal for memory-constrained edge hardware.
- **Numerical Parity**: Exported to ONNX (opset 17) with verified numerical parity against PyTorch ($7 \times 10^{-6}$ max absolute discrepancy).
- **Deployment**: Ready for **TensorRT (FP16)** engine compilation on NVIDIA Jetson.

---

## System Architecture & Methodology

1. **Backbone & Transfer Learning**: Pretrained MobileNetV3-Large feature extractor utilizing depthwise-separable convolutions to minimize parameter count and multiply-accumulate operations while preserving high representational capacity.
2. **Two-Phase Training Strategy**:
   - **Phase 1 (Epochs 1–3)**: The backbone weights are frozen, training solely the new 43-class linear classification head with AdamW ($\text{LR} = 1 \times 10^{-3}$) to prevent initial gradient shocks from disrupting pretrained features.
   - **Phase 2 (Epochs 4–15)**: The entire network is unfrozen and fine-tuned end-to-end with a lower learning rate ($\text{LR} = 1 \times 10^{-4}$) using Cosine Annealing and FP16 mixed precision.
3. **Data Augmentation**:
   - Random resized crops (0.7–1.0 scale), subtle rotations ($\pm 10^\circ$), and color jitter (0.2).
   - **Horizontal flipping is intentionally disabled**: In traffic sign recognition, directional arrows (e.g., Turn Left vs. Turn Right) carry critical semantic differences.
4. **Regularization**: Cross-entropy loss with **label smoothing (0.1)** to prevent overconfident predictions and calibrate confidence scores for downstream robotics controllers.

---

## Repository Structure

```
├── configs/
│   └── config.yaml              # Hyperparameters, augmentation settings, and paths
├── src/
│   ├── dataset.py               # Dataset loading, pre-processing, and augmentation
│   ├── model.py                 # MobileNetV3 backbone and classification head
│   ├── train.py                 # Two-phase training pipeline with early stopping
│   ├── evaluate.py              # Metrics evaluation, confusion matrix, and latency benchmarking
│   └── export_onnx.py           # ONNX export and parity verification
├── jetson/
│   ├── infer_jetson.py          # Standalone Jetson inference script (ONNX Runtime / TensorRT)
│   └── DEPLOYMENT.md            # Step-by-step Jetson edge deployment guide
├── notebooks/
│   └── project1_kaggle.ipynb    # End-to-end reproducible Kaggle notebook
├── outputs/
│   ├── best_model.pt            # Best trained PyTorch model checkpoint
│   ├── classifier.onnx          # Exported ONNX model
│   ├── classifier_meta.json     # Normalization and class metadata for deployment
│   ├── classes.json             # 43 class label mappings
│   ├── benchmark_val.json       # Measured latency and FPS benchmark results
│   ├── classification_report_val.txt  # Detailed precision, recall, and F1 per class
│   ├── confusion_matrix_val.png # Validation confusion matrix plot
│   └── training_curves.png      # Loss and accuracy curves across all 15 epochs
├── requirements.txt             # Python dependencies
└── README.md
```

---

## Dataset

- **Name**: German Traffic Sign Recognition Benchmark (GTSRB)
- **Source**: [Kaggle - GTSRB Dataset](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign)
- **Classes**: 43 traffic sign categories
- **Split**: 33,328 training images (85%) and 5,881 validation images (15%)

---

## Getting Started

### 1. Installation

Clone the repository and install dependencies:

```bash
git clone https://github.com/AshwinderPalSingh/Edge-AI-and-Data-Centre-Vision-project.git
cd Edge-AI-and-Data-Centre-Vision-project/project1_classification
pip install -r requirements.txt
```

### 2. Training

Set the dataset root and output directory in `configs/config.yaml` for your environment, then run:

```bash
python3 src/train.py --config configs/config.yaml
```

### 3. Evaluation & Benchmarking

Evaluate accuracy, generate the confusion matrix, and measure inference latency:

```bash
python3 src/evaluate.py --config configs/config.yaml
```

### 4. ONNX Export

Export the PyTorch model to ONNX with strict numerical validation:

```bash
python3 src/export_onnx.py --config configs/config.yaml
```

---

## Edge Deployment on NVIDIA Jetson

Complete deployment steps are documented in [jetson/DEPLOYMENT.md](jetson/DEPLOYMENT.md).

### 1. Build TensorRT Engine on Jetson
Transfer `outputs/classifier.onnx` to the Jetson device and compile using `trtexec`:

```bash
/usr/src/tensorrt/bin/trtexec \
    --onnx=classifier.onnx \
    --saveEngine=classifier.engine \
    --fp16 \
    --workspace=2048
```

### 2. Run Inference
The inference script operates without PyTorch (only requires OpenCV, NumPy, and TensorRT / ONNX Runtime):

```bash
python3 jetson/infer_jetson.py \
    --engine classifier.engine \
    --meta outputs/classifier_meta.json \
    --source 0
```

---

## Author

Ashwinder · Course project
