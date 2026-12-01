# LeftDrive

For destination-based driving across the CitySim grid, see [City-wide navigation](CITY.md). The Parcel Bay page below documents the earlier reproducible sign-relevance study.

The [camera clearance study](evaluation/CAMERA_CLEARANCE_STUDY.md) documents the overtaking experiment, frozen observations, baseline comparisons and live RViz mode.

**Depot to Parcel Bay** is a ROS 2 Humble and Gazebo Classic simulation. The car drives in the left lane, interprets roadside signs with the existing Project 1 MobileNetV3-Large export, and uses a COCO-pretrained YOLOv8n to detect other vehicles. Camera-derived lane geometry determines steering, sign applicability, vehicle following, and whether an alternate branch is available.

The evaluator runs separately and uses simulator truth to score the same drive. The vehicle has a kinematic Ackermann actuator with a 2.86 m wheelbase and bounded steering, acceleration, and braking. The world overlay uses visible painted fiducials to support navigation through junctions. This makes the experiment reproducible on this machine and limits the claim to an instrumented simulated road.

## Build and run

The working directory in the commands below is `robvisionproject/leftdrive`. Keep the sibling `project1_classification` directory at its original path. Use Ubuntu 22.04, ROS 2 Humble, Gazebo Classic 11, and an X11 display accessible to Gazebo. This machine renders through Mesa Intel ADL GT2. ROS 2 Gazebo plugins, Gazebo development headers, `git`, `curl`, `python3-pip`, and `colcon` are required.

```bash
cd leftdrive
source /opt/ros/humble/setup.bash
/usr/bin/python3 -m pip install --user -r requirements.txt
./scripts/fetch_assets.sh
colcon build --base-paths src --symlink-install
source install/setup.bash
```

The launch script automatically isolates its ROS domain and Gazebo master from default ROS sessions. Use a fresh `output` directory for each run. Set `gui:=true` to open Gazebo, or omit it for headless execution. Each recorded run contains an annotated driver video, raw camera video, frame decisions, per-pose evaluation, and a final JSON score.

| Milestone | Command |
|---|---|
| Bend, stop sign, two turns, Parcel Bay | `./scripts/run.sh scenario:=clear output:=runs/m1 gui:=true` |
| Competing approaches | `./scripts/run.sh scenario:=competing output:=runs/m2 gui:=true` |
| Slow lead vehicle | `./scripts/run.sh scenario:=slow output:=runs/m3-slow gui:=true` |
| Queue that clears | `./scripts/run.sh scenario:=queue output:=runs/m3-queue gui:=true` |
| North blocked, west diversion | `./scripts/run.sh scenario:=detour output:=runs/m4-detour gui:=true` |
| Both permitted branches blocked | `./scripts/run.sh scenario:=blocked output:=runs/m4-blocked gui:=true` |
| Full demonstration with queue, pull-off, blockage, and delivery | `./scripts/run.sh scenario:=delivery output:=runs/demo gui:=true` |

The GUI defaults to an overview of the depot approach. In Gazebo, select `ego` and use the model follow command to follow it. During a run, the camera topics are under `/leftdrive/front` in ROS domain 54 and the GUI connects to port 11460. The batch lifecycle closes the viewer after the result is written. To leave Gazebo running for inspection, add `batch:=false`. Publish commands only to a separate throwaway run when manually testing actuation.

## Project 1 verification

The original report, configuration, dataset transforms, model builder, deployment script, checkpoint and example crops were inspected in the sibling project. The report describes a cropped, single-sign GTSRB ImageFolder dataset. The report contact sheet and supplied example support that interpretation. The full training image archive is absent from this workspace. The supplied `benchmark_val.json` reports 99.983% validation accuracy and 6.16 ms CUDA inference on the original validation run. Simulator proposal recall and crop accuracy are measured separately below. [Official GTSRB dataset and class information](https://github.com/houbensebastian/GermanTrafficSignBenchmarks).

| Item | Verified value |
|---|---|
| Architecture | ImageNet-initialized torchvision MobileNetV3-Large, 43-output linear classifier, checkpoint dropout setting 0.2 |
| Input | Float32 RGB NCHW, `1×3×224×224`. OpenCV BGR image is resized to short side 255, center-cropped to 224 and converted to RGB |
| Normalization | Divide by 255, subtract `[0.485, 0.456, 0.406]` and divide by `[0.229, 0.224, 0.225]` |
| Output | 43 logits from `logits` in lexicographic ImageFolder order, followed by the original softmax |
| Ordering | `0, 1, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 2, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 3, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 4, 40, 41, 42, 5, 6, 7, 8, 9` |

Run the original deployment entry point from the project root.

```bash
cd ..
/usr/bin/python3 project1_classification/jetson/infer_jetson.py \
  --onnx project1_classification/outputs/classifier.onnx \
  --meta project1_classification/outputs/classifier_meta.json \
  --source project1_classification/examples/speed_limit_20.png
cd leftdrive
```

The original run returned class `0` at **0.9447**, followed by class `8` at 0.0022 and class `1` at 0.0018. The notebook's separate `testpic.png` example produced raw class `38` at 0.3318, then `34` at 0.1432 and `39` at 0.0345. The ROS adapter loads the same ONNX graph, imports the original preprocessing and softmax, and caps the ONNX Runtime CPU thread pool. Its input is a proposal crop. It uses the checkpoint probabilities directly.

| GTSRB ID | Meaning | Mission action |
|---|---|---|
| 14 | Stop | Commit a stop, brake to the line, dwell, then continue if the corridor is clear |
| 12 | Priority road | Retain the legal route and junction approach speed, subject to vehicle following |
| 0 | 20 km/h limit | Verified original example. The mission actuator already caps speed below this limit |
| 33, 34 | Turn right ahead, turn left ahead | Checkpoint vocabulary only. The simulated experiments use the verified stop and priority pair |
| 38, 39 | Keep right, keep left | Checkpoint vocabulary only |
| Other IDs | Other GTSRB signs | Logged if proposed. Only the two mission classes can commit an action |

The checkpoint has roadside-sign classes and no traffic-light states. A light phase would require a different observation and action mapping.

| Local artifact | SHA-256 |
|---|---|
| `outputs/best_model.pt` | `4c0ead0617728fce099afc26f27cfca4945ea0628ccc0b077dc3a9e9ae98784a` |
| `outputs/classifier.onnx` | `55c023f01f0657874914ea08ae0ac51c5264ff7580f375ae4be6da81a6bad6c8` |
| `outputs/classes.json` | `947d6f8ebbaa79ab311b3e308a22ebe8ae4cd8cdd76a709781ece3945e23c1de` |
| `outputs/classifier_meta.json` | `1e1b82310cd098957482a15985f6cb83ce30b1fc72aea00d4948d0ae3545433e` |

## World and route

| Candidate inspected | Geometry and camera view | Decision |
|---|---|---|
| OSRF CitySim `simple_city.world` | Flat street grid near mission area. North–south roads are 7.4 m wide, east–west roads are 8.4 m wide. Sidewalks, scaled houses, vegetation, painted corridors, and reliable branch visibility at the chosen junction. Built-in residential textures were checked from the vehicle camera | Selected. Adapts the existing grid to two left-hand approaches and a common named destination. [Pinned source](https://github.com/osrf/citysim/tree/3928b08e2598f5ead2e9b24640fe1bde262a136d) |
| OSRF Mcity from `car_demo` | Classic loads the textured OBJ mesh at scale 0.254. The mesh includes curves, a freeway interchange, double-yellow marking groups and crosswalks. Urban and freeway assets span hundreds of metres. Baked road markings and larger geometry make a small left-hand branching experiment harder to adjust and audit | Downloaded and rendered as a candidate. [Pinned source](https://github.com/osrf/car_demo/tree/38a4686dd573739dcd237187030efba3ce4913b0) |

CitySim is pinned at `3928b08e2598f5ead2e9b24640fe1bde262a136d` under Apache-2.0. The Gazebo Models repository is pinned at `8163eb4b5e7e21985c6591d1c0bfb56468c0093f` and documents Creative Commons Attribution 3.0. Mcity's repository identifies Apache 2.0 in its package metadata. The fetch script downloads the pinned CitySim checkout and the required Gazebo model directories. The locally retained CitySim base is unedited. A deterministic composition stage copies the environment, retains roads, sidewalks, terrain and available local props, and strips legacy Prius, traffic-light, actor, and GUI plugins. The scenario additions are generated into each run's `mission.world`, materials, and `truth.json`. [CitySim license](https://github.com/osrf/citysim/blob/3928b08e2598f5ead2e9b24640fe1bde262a136d/LICENSE), [Gazebo Models license](https://github.com/osrf/gazebo_models/blob/8163eb4b5e7e21985c6591d1c0bfb56468c0093f/LICENSE), [Mcity package metadata](https://github.com/osrf/car_demo/blob/38a4686dd573739dcd237187030efba3ce4913b0/car_demo/package.xml).

The operator's route starts at the depot south of Post Office Junction. The normal north route turns left at Library Corner and right at Bay Junction, then reaches Parcel Bay. The diversion turns left at Post Office Junction and right at West Corner, continuing north to the same bay. The graph supplies branch permission and ordered marker IDs. Marker world coordinates appear only in generated simulator and evaluator files. Marker 125 visually identifies Parcel Bay, where independent scoring uses a 2.5 m radius. The mandatory stop line is below the intersection with the applicable sign on the left shoulder. The competing sign faces into the west approach and can appear in the left half of the inbound camera. The detour blockage is placed on the north branch within view before the last diversion point.

```mermaid
flowchart LR
    D[Depot] --> P[Post Office Junction]
    P --> N[North Road]
    P --> W[West Road]
    N --> L[Library Corner]
    W --> C[West Corner]
    L --> B[Bay Junction]
    C --> B
    B --> G[Parcel Bay]
```

The Classic smoke tests verified a launched world, 960×540 RGB camera frames in ROS 2, and motion on the stock Prius Ackermann plugin. A 2 m/s and 0.2 rad command in the example produced approximately 7.14 m forward displacement and 2.46 m lateral displacement in five wall-clock seconds. The stock dynamic model drifted after spawn on the town road. The experiment therefore uses a bounded kinematic actuator in Classic for repeatable turns and stopping. Camera and terrain previews showed usable scale after adjusting camera pitch and sign placement. Development revealed a house normal-map lookup, a cross-model wheel texture path, and a decorative ocean material spelling warning. The delivered launch adds the missing lookup paths and pinned asset. Road, vehicle, sign and marker textures rendered in the evaluated driver views. See the model and world evidence files below.

## Second pretrained model

| Candidate | Published data, I/O and compute | Finding on this machine |
|---|---|---|
| YOLOPv2, MIT repository, official V0.0.1 TorchScript | BDD100K dashcam images. Letterboxed RGB in `[0,1]` with 640 px width. Detection heads and anchor grids are decoded and NMS-filtered. Drivable and lane masks are unpadded to camera size. The paper reports 91 FPS on a Tesla V100 | CPU replay was substantially slower. The curve/approach masks picked up some markings and road patches. The near-obstacle frame lost its road mask, and the outputs still required inference of the left lane and lane permissions. [Paper](https://arxiv.org/abs/2208.11434), [Repository](https://github.com/CAIC-AD/YOLOPv2/tree/9388c6aa55f3bf5a878679a1338bb090cff6a256), [Checkpoint release](https://github.com/CAIC-AD/YOLOPv2/releases/tag/V0.0.1) |
| YOLOv8n COCO, AGPL-3.0 release | 80 COCO classes. BGR camera inputs pass through Ultralytics letterboxing, RGB conversion and `[0,1]` normalization. Outputs are boxes, confidence and class after NMS. The published table gives 80.4 ms CPU ONNX and 0.99 ms A100 TensorRT at 640 px | Selected. The two 576 px passes use the full frame and a crop around the road's vanishing region. CPU performance fit the tested simulator rates. Prototype tests missed a grey SUV until late. The final runs use a textured hatchback and keep lane geometry, projection and sign recognition explicit. COCO includes stop sign and traffic light, and lacks priority-road signs. [Ultralytics documentation](https://docs.ultralytics.com/models/yolov8/), [Checkpoint release](https://github.com/ultralytics/assets/releases/tag/v8.3.0), [Model card](https://huggingface.co/Ultralytics/YOLOv8), [COCO labels](https://github.com/ultralytics/ultralytics/blob/v8.4.109/ultralytics/cfg/datasets/coco.yaml) |
| Depth Anything V2 Small, Apache-2.0 weights | ViT-S, 24.8 M parameters, synthetic supervision and teacher-labeled real imagery. Original pipeline accepts an RGB image, uses ImageNet normalization, resizes around 518 to a multiple of 14, and estimates per-pixel relative depth. CPU or GPU inference is available | Checkpoint availability verified. It would still require road and vehicle association and metric calibration for headway. A separate metric variant exists for outdoor driving scenes. This finalist was reviewed without a local run or latency measurement. [Paper](https://arxiv.org/abs/2406.09414), [Repository](https://github.com/DepthAnything/Depth-Anything-V2), [Small checkpoint](https://huggingface.co/depth-anything/Depth-Anything-V2-Small/blob/main/depth_anything_v2_vits.pth) |

Selected `yolov8n.pt` from Ultralytics assets `v8.3.0` has SHA-256 `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36`. Optional YOLOPv2 `V0.0.1/yolopv2.pt` has SHA-256 `f2a8c8374203ae3e67ff9c184e931f763957de92a993b23269e4e721627f1f8c`. To download both and compare locally, run the following on selected PNG or JPEG frames from the drive.

```bash
./scripts/fetch_assets.sh --finalist
/usr/bin/python3 scripts/benchmark_models.py \
  evidence/model_frames/bend.jpg evidence/model_frames/junction.jpg \
  evidence/model_frames/lead.jpg evidence/model_frames/turn.jpg \
  evidence/model_frames/blocked.jpg \
  --output runs/model-comparison/results.json
```

## Camera-only control and evaluator

- `leftdrive_perception` subscribes to one ROS compressed RGB stream. It publishes timestamped road markings, visible marker pixels and local projections, Project 1 proposals and posteriors, and YOLO vehicle boxes. `leftdrive_driver` subscribes to those observations. Both receive `/clock` for timestamp checks. Scoring, traffic animation, and simulator entities run outside the driving nodes.
- A flat IPM uses the fixed 960×540 camera, 1.92 rad horizontal FOV, 0.32 rad downward pitch, 1.88 m height, and 2.31 m rear-axle-relative forward offset. The active left lane is fitted from ordered visible paint markers and refined against the painted left edge. A short egocentric memory uses overlapping tracked markers to estimate inter-frame motion, with bounded command integration if too few are visible. Controller speed drops with weak support. It stops after a brief corridor timeout.
- Vehicle range comes from a ray through the detected box's lower midpoint. The ego bumper offset and a 0.62 m development margin convert the range to a conservative clearance estimate. The estimate is sensitive to truncated boxes, tire and bumper geometry, camera pitch, and shallow ray angles. Range is valid only over flat pavement and the controller limits it to the forward corridor and approximately 28 m. The configurable standstill gap is 2.1 m and the moving following time is 1.15 s, plus 0.45 s delay and a 1.5 m/s² braking allowance. The speed cap solves the stopping-distance inequality with a stationary lead as the conservative case.
- A visible vehicle must remain approximately stationary relative to the junction marker before the driver requests a diversion. The alternate branch needs visible corridor evidence and a clear near section. The all-blocked scenario requires observed vehicles in both legal approaches. A persistent close stop beyond the diversion point also produces a blockage reason. Camera and inference timeouts send zero speed. The actuator separately rejects expired commands and limits speed, steering and acceleration.
- The evaluator loads its own truth manifest, uses simulator actor poses to measure headway, checks traffic overlaps using oriented footprint rectangles, and independently scores the stop line and goal. Lane departures count entries beyond 1.45 m from either designed lane centerline and have a 1.17 m re-entry threshold. Impact contact dynamics and static-object collisions are outside the kinematic traffic-overlap metric. See `frames.jsonl` for the input to each decision and `trajectory.jsonl` for simulator-only scoring.
- `camera_command_sim_ms` is the camera header to command delay on the ROS simulation clock. `after_image_receive_ms` is receipt to command on the wall monotonic clock, excluding the camera transport before the first receipt. `traffic_ms` covers both YOLO passes and box merge.

## Sign relevance experiment

A color and shape proposal stage locates red stop octagons and yellow priority diamonds. Proposals are classified using the 43-way Project 1 model. The same model and proposals feed all comparison methods. The original experimental settings and raw metrics are available in the frozen study archive. IoU-based evaluator matching produces a proposal denominator separately from top-1 accuracy on adequately proposed crops.

The geometry method fits the local left-edge reference from the ego corridor, estimates a signpost base using image contrast around a face-size prior, and falls back to a nominal-size range if the foot is occluded. For each observation, the score is a Gaussian penalty on the lateral offset from the expected 2.03 m left shoulder, with 0.62 m scale, multiplied by an approach-window term. The face-size fallback gets 0.91 weight. The rolling relevance average is multiplied by a consistency penalty from the spread of the lateral offsets. The class posterior is averaged separately over up to nine observations. Geometry commits when at least three observations are present, the top class probability reaches 0.58, the approach score reaches 0.57, and the junction gate is within 12.8 m. Competing accepted labels within the score margin trigger a slower approach. A commitment is latched just for that junction. The single-frame baseline uses one posterior and the left-half rule. The temporal baseline uses the same track and voting machinery with the left-half rule.

| Closest work | Mechanism and overlap |
|---|---|
| Timofte et al., *Combining Traffic Sign Detection with 3D Tracking* and *Multi-view Traffic Sign Detection, Recognition, and 3D Localisation* | Multi-frame detection, track fusion and localization are established techniques. Here, short-term fusion stabilizes sign meaning and local shoulder evidence governs applicability. [Tracking manuscript](https://btsd.ethz.ch/shareddata/publications/Timofte-BOOK-2011-preprint.pdf), [Multi-view paper](https://www.research-collection.ethz.ch/entities/publication/8e940652-3e8e-493c-8e03-a961619fd24d) |
| Wang et al., *OpenLane-V2* | Explicitly benchmarks relationships between perceived lanes and traffic elements. The local implementation uses an interpretable projected-post/shoulder residual within a known left-hand approach. [Paper](https://arxiv.org/abs/2304.10440), [Benchmark](https://github.com/OpenDriveLab/OpenLane-V2) |
| Yang et al., *SignEye* | Assigns interpreted sign units to egocentric roads and lanes, then combines the assignments with a route graph to support guidance. It already covers sign applicability and route-aware interpretation. The comparison here isolates temporal shoulder consistency under controlled camera frames and simple stop/priority actions. [Paper](https://arxiv.org/abs/2411.11507) |
| Chang et al., *Driving by the Rules* | MapDR evaluates the correspondence between sign rules and vectorized lane centerlines. Here the reference is an online local corridor inferred from the same camera as the sign. [Paper](https://openaccess.thecvf.com/content/CVPR2025/papers/Chang_Driving_by_the_Rules_A_Benchmark_for_Integrating_Traffic_Sign_CVPR_2025_paper.pdf) |
| Codevilla et al., *On Offline Evaluation of Vision-based Driving Models* | Evaluates whether offline driving predictions agree with closed-loop behavior. This experiment uses fixed-frame sign replay to diagnose perception and a second run matrix to measure the resulting vehicle actions. [Paper](https://openaccess.thecvf.com/content_ECCV_2018/papers/Felipe_Codevilla_On_Offline_Evaluation_ECCV_2018_paper.pdf) |
| Smirnova et al., *TrafficSignBench* | Explicit rule-compliance scoring over procedural closed-loop scenarios is also established. The local experiment's scope is a paired test of a specific camera-only approach association score. [Preprint](https://arxiv.org/abs/2609.38463) |

Development uses approach shapes and seeds 0 and 1. The held-out matrix uses seeds 10, 11 and 12 with different approach curves, sign distances, lighting, spawn offsets and queue timing. The applicable-sign pair changes only the governing sign from stop to priority. The irrelevant-sign pair changes only the other approach's sign to priority. The design also includes clear, partially occluded, slow-lead, clearing-queue, open-diversion, and all-blocked cases. The scenario family and source fingerprint are saved before launch. All three methods share the same policy apart from the sign-decision logic.

```bash
/usr/bin/python3 scripts/experiment.py --jobs 3
/usr/bin/python3 scripts/replay.py runs/current-study/*-geometry \
  --output runs/current-study/replay.json
/usr/bin/python3 scripts/summarize.py runs/current-study runs/current-study/replay.json \
  --output runs/current-study/summary.json
/usr/bin/python3 scripts/montage.py \
  runs/current-study/competing-10-geometry runs/current-study/applicable_priority-10-geometry \
  runs/applicable-change.mp4 --labels 'Applicable STOP' 'Applicable priority road'
/usr/bin/python3 scripts/montage.py \
  runs/current-study/competing-10-geometry runs/current-study/irrelevant_priority-10-geometry \
  runs/irrelevant-change.mp4 --labels 'Other approach STOP' 'Other approach priority road'
```

The commands above run the delivered revision. The original 27-run study used a frozen earlier controller and is reproducible from the archived source in the evaluation report. Fixed-frame replay uses recorded model observations and the same ordered pre-decision frames for all three methods. The human-authored applicability mapping is in `evaluation/applicability.json`. Per-frame sign boxes are projected independently from time-aligned evaluator poses and camera calibration. Four decision frames were boxed manually, and the review labels include a hash of each source recording. The scorer matches a proposal at IoU ≥ 0.36 and reports class accuracy among those matches. Its visibility proxy requires the four face corners to be in frame and the shorter projected edge to be at least 13 px. This includes the partially occluded sign by design. The box labels therefore describe known rendered placements, with visibility subject to occlusion and message timestamp alignment. The sign-decision and stop-execution metrics address different failure stages. A stop due to blockage is scored separately from arrival.

## Results and evidence

In the 27-drive frozen experiment, sign-to-approach geometry produced **0/9** wrong sign actions versus **1/9** for each image-side baseline. The benefit came from one irrelevant-priority case. The paired bootstrap interval was **−33.3 to 0.0 percentage points** against each baseline. Identical-frame replay attributed the difference to choosing the wrong approach. Applicable sign proposal recall was **132/132** within the defined visibility window, with **132/132** Project 1 correct classifications on the matched crops.

The frozen geometry controller arrived in **7/9** drives, completed the open diversion, and stopped in the all-blocked case. It also stalled after the moving queue cleared. The delivered revision recovers near-junction geometry from downstream visual markers and passed the queue regression. The full demonstration and all-blocked run were also verified. See the [evaluation report](evaluation/RESULTS.md) for timing, failure modes, range errors, videos, and exact frozen reproduction commands.
