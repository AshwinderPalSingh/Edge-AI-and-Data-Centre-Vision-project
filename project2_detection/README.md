# PPE object detection

This exercise fine-tunes YOLOv8n for construction-site safety imagery. The model predicts boxes for 10 classes, including people, hardhats, masks, safety vests, their absence labels, cones, machinery and vehicles. Training used 2,605 images at 640 × 640 for 100 epochs, with 114 validation and 82 held-out test images.

| Metric | Validation | Held-out test |
| --- | ---: | ---: |
| mAP@0.50 | 0.8059 | 0.7594 |
| mAP@0.50–0.95 | 0.4862 | 0.4542 |
| Precision | 0.8866 | 0.8586 |
| Recall | 0.7303 | 0.7155 |

## Train, evaluate and export

Use the [Kaggle notebook](notebooks/project2_kaggle.ipynb) or download the [Construction Site Safety dataset](https://www.kaggle.com/datasets/snehilsanyal/construction-site-safety-image-dataset-roboflow) and edit the dataset and output paths in `configs/data.yaml` and `configs/config.yaml`. Run these commands from `project2_detection`.

```bash
python -m pip install -r requirements.txt
python src/check_dataset.py --data configs/data.yaml
python src/train.py --config configs/config.yaml
python src/evaluate.py --config configs/config.yaml --split test
python src/export_onnx.py --config configs/config.yaml
```

## Run the evaluated export

The recorded model bundle is in [`results/jetson_bundle_p2/`](results/jetson_bundle_p2/). It contains the evaluated PyTorch weights, ONNX export, label metadata, per-class metrics and training history. The export accepts a letterboxed RGB `1 × 3 × 640 × 640` tensor and returns `1 × 14 × 8400`. The inference script performs confidence filtering, class-aware non-maximum suppression and conversion to original-image coordinates. [Jetson deployment guide](jetson/DEPLOYMENT.md) · [Full test metrics](results/jetson_bundle_p2/eval_summary_test.json)

The construction-site detector and the road-vehicle detector in the rover use different checkpoints and class vocabularies. [Phase 2 perception setup](../leftdrive/README.md)
