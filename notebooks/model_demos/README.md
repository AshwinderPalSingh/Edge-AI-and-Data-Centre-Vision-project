# Executed model demonstrations

**Edge AI and Data Centre Vision · Course project by Ashwinder**

Open an `.ipynb` in Jupyter or VS Code to view the saved predictions and figures. The code cells have already run. Each notebook demonstrates one test case.

| Notebook | Input | What to show |
| --- | --- | --- |
| [01 · Traffic-sign classifier](01_Traffic_Sign_Classifier.ipynb) | Official GTSRB test crop | Expected class, prediction and top-three probabilities |
| [02 · PPE detector](02_PPE_Detector.ipynb) | Original held-out Construction Site Safety image | Dataset boxes, detected boxes and same-class IoU matches |
| [03 · Road-vehicle detector](03_Road_Vehicle_Detector.ipynb) | KITTI Raw left RGB image | Vehicle boxes and the result of the extra crop pass |
| [04 · YOLOPv2 comparison](04_YOLOPv2_Road_Perception.ipynb) | Same KITTI Raw image | Vehicle boxes, lane markings and drivable-area mask |
| [05 · Temporal camera clearance](05_Temporal_Clearance_Model.ipynb) | One held-out Gazebo encounter | Camera frame, fitted clearance scores, decision and evaluator label |
| [06 · Depth Anything V2 comparison](06_Depth_Anything_V2_Comparison.ipynb) | Same KITTI Raw image | Relative-depth map from a supplementary comparison |

[Download all six notebooks and sample inputs as a ZIP](https://github.com/AshwinderPalSingh/Edge-AI-and-Data-Centre-Vision-project/releases/download/v1.0.0/Executed_Model_Demo_Notebooks.zip).

## Run the notebooks again

Keep `samples/` next to the notebooks. Clone the [course repository](https://github.com/AshwinderPalSingh/Edge-AI-and-Data-Centre-Vision-project), then put this folder inside the checkout or set `EDGE_VISION_REPO` to the checkout path before starting Jupyter.

Use a Python kernel with NumPy, OpenCV, Matplotlib and ONNX Runtime for notebooks 01 and 02. The road notebooks add PyTorch and Ultralytics. The depth notebook also uses Transformers, Pillow and SciPy. The two road notebooks retrieve the pinned checkpoints if they are absent. For the depth notebook, set `EDGE_VISION_DEPTH_CHECKPOINT` to a local model directory to use cached weights.

The `samples/` folder contains the exact inputs and dataset annotation records used for the saved example outputs. The clearance notebook uses the archived sequence of observations for one encounter to preserve the model’s temporal input.
