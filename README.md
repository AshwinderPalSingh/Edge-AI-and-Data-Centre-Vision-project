# Edge AI and Data Centre Vision

**Course project by Ashwinder.** The main project is a 43-class traffic-sign classifier. A separate object detection exercise fine-tunes YOLOv8n for construction-site safety. Phase 2 puts the sign classifier into a single-camera rover pipeline for testing in ROS 2, Gazebo Classic, and RViz.

![Loss and accuracy curves for the traffic-sign classifier](reports/figures/p1/training_curves.png)

## Models and results

| Work | Method | Measured result |
| --- | --- | --- |
| **Traffic-sign classification** | MobileNetV3-Large with a 43-class head, trained on GTSRB. The backbone was frozen for three epochs and then fine-tuned. | **99.98% validation accuracy** (5,880/5,881 crops), 0.9999 macro F1, and 6.16 ms per crop on Tesla T4. |
| PPE object detection | YOLOv8n fine-tuned on 10 construction-site classes for 100 epochs. | **0.759 mAP@0.50** and 0.454 mAP@0.50–0.95 on 82 held-out images. |
| Phase 2 road perception | Sign proposals, approach geometry, road-vehicle detection, monocular range estimates, and temporal clearance scoring. | At 30% pass-approval coverage, false clearances fell from **36.24% to 32.77%** on the initial holdout and from **37.09% to 34.43%** on six additional simulated streets. |

The classifier result measures cropped signs on the validation split used for checkpoint selection. The rover clearance numbers come from controlled simulation. Both trained models have ONNX exports and Jetson deployment instructions. The recorded latency measurements used Tesla T4 hardware.

## Repository guide

| Directory | Contents |
| --- | --- |
| [`project1_classification/`](project1_classification/) | Classifier source, training notebooks, a sample sign, trained checkpoint, ONNX export, and validation metrics. |
| [`project2_detection/`](project2_detection/) | PPE training, dataset checks, evaluation and export code, notebooks, and the evaluated model bundle. |
| [`leftdrive/`](leftdrive/) | ROS 2 perception and control nodes, Gazebo scenario generation, RViz setup, evaluator, and replay benchmarks. |
| [`reports/`](reports/) | Technical report sources and figures for the two model-training experiments. |

## Project report and presentation

[Project report (.docx)](https://github.com/AshwinderPalSingh/Edge-AI-and-Data-Centre-Vision-project/releases/download/v1.0.0/Edge_Vision_Project_Report_102309076.docx) · [PowerPoint presentation (.pptx)](https://github.com/AshwinderPalSingh/Edge-AI-and-Data-Centre-Vision-project/releases/download/v1.0.0/Edge_Vision_Project_Presentation_102309076.pptx)

## Executed demo notebooks

[Open the six notebooks](notebooks/model_demos/) to see one dataset case per model with predictions and figures already saved. The [downloadable bundle](https://github.com/AshwinderPalSingh/Edge-AI-and-Data-Centre-Vision-project/releases/download/v1.0.0/Executed_Model_Demo_Notebooks.zip) also includes the sample images and annotation files.

## Try the sign classifier

You can run the checked-in export on the sample sign without a training dataset.

```bash
git clone https://github.com/AshwinderPalSingh/Edge-AI-and-Data-Centre-Vision-project.git
cd Edge-AI-and-Data-Centre-Vision-project
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy opencv-python onnxruntime
python project1_classification/jetson/infer_jetson.py \
  --onnx project1_classification/outputs/classifier.onnx \
  --meta project1_classification/outputs/classifier_meta.json \
  --source project1_classification/examples/speed_limit_20.png
```

The sample is a 20 km/h sign. The script returns GTSRB class `0` using the exported class-index mapping. See the [classifier guide](project1_classification/README.md) and [Jetson instructions](project1_classification/jetson/DEPLOYMENT.md) for training, evaluation, export and deployment.

## Reproduce model training

1. For classification, open the [GTSRB notebook](project1_classification/notebooks/project1_kaggle.ipynb) and attach the [GTSRB dataset](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign). The notebook prepares the class folders and uses seed 42 to split 33,328 training and 5,881 validation crops.
2. For detection, open the [PPE notebook](project2_detection/notebooks/project2_kaggle.ipynb) and attach the [Construction Site Safety dataset](https://www.kaggle.com/datasets/snehilsanyal/construction-site-safety-image-dataset-roboflow). The split is 2,605 training, 114 validation and 82 test images.
3. Set `CODE_DIR` and `DATA_ROOT` in the notebook to match the code and image datasets you attached, then select a GPU accelerator. For standalone runs, edit the paths in the relevant [`configs/`](project1_classification/configs/) or [detector config](project2_detection/configs/).

The [classifier export](project1_classification/outputs/classifier.onnx) accepts a normalized `1 × 3 × 224 × 224` RGB crop and returns 43 logits. The [PPE export](project2_detection/results/jetson_bundle_p2/detector.onnx) accepts a letterboxed `1 × 3 × 640 × 640` image and returns box and class scores. Its deployment script runs non-maximum suppression after inference. See the [PPE deployment guide](project2_detection/jetson/DEPLOYMENT.md) and [test metrics](project2_detection/results/jetson_bundle_p2/eval_summary_test.json).

## Phase 2 · Run the rover

Use Ubuntu 22.04 with ROS 2 Humble, Gazebo Classic 11, `gazebo_ros` plugins, RViz and `colcon`. Gazebo needs a working render display. See the [LeftDrive setup guide](leftdrive/README.md) for the dependencies and scenario options.

```bash
cd leftdrive
source /opt/ros/humble/setup.bash
/usr/bin/python3 -m pip install --user -r requirements.txt
./scripts/fetch_assets.sh
colcon build --base-paths src --symlink-install
./scripts/rover.sh clearance_mode:=shadow record:=true
```

Use **2D Goal Pose** in RViz to choose a destination. **Front RGB** shows the raw camera stream. **Camera decisions** shows sign interpretation, tracked traffic, and overtaking clearance. Shadow mode records the estimate alongside the controller. Scenario scores use simulator truth in a separate evaluator. [City scenarios and controls](leftdrive/CITY.md)

## Reproduce the clearance results

The frozen observations let you rerun both split evaluations without starting Gazebo. Use the Python dependencies from the rover setup and run these commands from `leftdrive`.

```bash
/usr/bin/python3 scripts/test_clearance.py
/usr/bin/python3 scripts/benchmark_clearance.py \
  evidence/vision_clearance_observations.json.gz runs/clearance-audit
/usr/bin/python3 scripts/benchmark_clearance.py \
  evidence/vision_clearance_replication_observations.json.gz runs/clearance-replication \
  --frozen-model runs/clearance-audit/model.json
```

See the [experiment design and results](leftdrive/evaluation/CAMERA_CLEARANCE_STUDY.md), [risk–coverage plot](leftdrive/evaluation/vision_clearance_risk_coverage.png), and [Gazebo demonstrations](https://github.com/AshwinderPalSingh/Edge-AI-and-Data-Centre-Vision-project/releases/tag/v1.0.0). The recorded gated trial withheld a pass where the camera could not assess incoming traffic at the next junction.

## References and assets

[MobileNetV3](https://arxiv.org/abs/1905.02244) · [German Traffic Sign Recognition Benchmark](https://github.com/houbensebastian/GermanTrafficSignBenchmarks) · [Ultralytics YOLOv8](https://docs.ultralytics.com/models/yolov8/) · [CitySim](https://github.com/osrf/citysim) · [KITTI Raw](https://www.cvlibs.net/datasets/kitti/raw_data.php)

Training datasets and simulator dependencies are obtained separately. The simulator fetch script pins asset revisions and verifies the road-detector checkpoint hash. [Asset and model provenance](leftdrive/README.md)
