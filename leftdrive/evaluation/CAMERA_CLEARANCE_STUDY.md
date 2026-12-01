# Temporal camera evidence for overtaking clearance

This study asks whether recent monocular observations improve an overtaking clearance decision when a car is geometrically visible but too small or occluded to produce a reliable track. It adds two-view confirmation evidence to a calibrated region model with the same detector, geometry, bypass path and current observation age. At 30% approval coverage, temporal evidence reduced false clearances by 3.47 percentage points in the initial test and 2.66 points in an independent replication. The benefit survived in a simpler temporal variant. The study supports a claim about ranking opportunities in controlled simulation, where unassessed junction approaches still prevent live clearance.

## Method

The driver queries an upcoming pass only when the existing planner has found a stationary lead obstruction and has room to pass. It samples candidate positions in the opposing lane and the lane it will return to. The farthest modeled position depends on the pass distance, rover speed cap and assumed maximum oncoming speed. For a previous camera frame, the system projects each sampled position farther up the road by its hypothesized motion since that frame. It projects a vehicle-sized upright envelope, then measures how much of that envelope is in view, how many pixels it would cover, and whether the detector's extra crop processed that area. Nearer detections can occlude the envelope. The projection uses camera calibration and image-derived pose. [Estimator](../src/leftdrive_ros/leftdrive_ros/clearance.py), [driver integration](../src/leftdrive_ros/leftdrive_ros/city_driver.py)

A regularized logistic model estimates the probability of a usable detection for each projected envelope. For probes at least 270 ms apart, up to 1.2 seconds of past frames contribute to a two-detection score. Capping the result by the best single-probe score reduces the effect of repeatedly observing the same view. This combination is a feature for the region classifier. Its numerical value depends on the modeled probes and camera conditions. The region classifier also uses the projected exposure, latest single-probe detectability, approach reach and image age. It is fitted on the study's controlled distribution. [Estimator](../src/leftdrive_ros/leftdrive_ros/clearance.py)

During a live pass assessment, a tracked conflict gives an occupied decision. A stale image, an unassessed junction ingress or inadequate evidence gives unknown. Otherwise, the region score is compared with a threshold chosen on a separate calibration split. The default `shadow` mode displays and logs this assessment alongside the active planner. The `gate` option applies it as an additional prerequisite before starting a pass. The clearance estimator has the existing front camera and static route map as inputs. Ground truth is confined to capture and scoring. [ROS driver inputs](../src/leftdrive_ros/leftdrive_ros/nodes.py), [capture harness](../scripts/capture_clearance.py)

## Experimental design

The rendered Gazebo dataset contains 16 fixed-view scenes on eight CitySim streets. Each street has two stationary occluder placements. The target is a hatchback or an SUV in the opposing lane, at 2 m intervals from 10 to 74 m. Each scene has a matched empty image with the same camera pose and occluder. The capture uses the city camera mounts and textures. The research capture removes animated water and unrelated traffic to isolate changes caused by the target. Six scenes are assigned to model fitting, four to threshold calibration and six to testing. The split is by street. [Render protocol](../scripts/capture_clearance.py)

A target's physical exposure is approximated by the changed pixels in its independently projected envelope relative to the matched empty frame. An association qualifies as a usable detection if it covers enough of the visible target, falls in the correct lane and meets the predefined range tolerance. The code checks for background changes outside the allowed target region. A usable track proxy requires two qualifying detections within one second. The first exposure can be left-censored at the far end of the sweep. [Exposure and association criteria](../scripts/benchmark_clearance.py)

The replays sweep eight decision distances, two oncoming speeds, three crop phases and three image-delivery delays. For each combination there is an empty and a target-present case. The stationary camera does not move during the short approach history, and the camera samples are nonconsecutive distance steps from the Gazebo sweep. Experiment time comes from range step divided by speed. The evaluation labels an oncoming conflict by overlap between the fixed bypass envelope and the independently specified actor motion. It counts an observed track as late if it arrives after commitment or within the last 650 ms before overlap, whichever happens earlier. [Replay protocol](../scripts/benchmark_clearance.py)

| Comparison | Camera evidence |
| --- | --- |
| Existing bypass | Current opposing-lane markings and predicted track conflicts |
| Geometry | Projected visibility of the corridor and predicted track conflicts |
| Single-view detectability | Latest image and fitted detection support across the corridor |
| Calibrated region baseline | Same fitted inputs and age as the region model, using the latest image |
| Temporal region evidence | Adds two-view evidence along projected histories of oncoming hypotheses |
| Fixed-position ablation | Uses the same temporal scoring but samples the current position in past images |

The primary outcome is the fraction of false clearances among granted clearances at 30% coverage. Coverage is the fraction of recorded opportunities approved for a pass. All methods use the same tracked-conflict veto and may only approve opportunities in their support. Scores tied at a coverage boundary contribute proportionally. The paired bootstrap resamples whole streets. Three holdout streets limit the precision of these intervals even though they produce many decision variants. Region ranking is evaluated on the frozen straight-road maneuver. The live gate additionally abstains when it cannot assess a relevant junction approach. [Scoring protocol](../scripts/benchmark_clearance.py)

## Held-out results

The initial held-out streets produced 1,728 opportunities, of which 774 contained a modeled conflict. At 30% approval coverage, motion-projected history reduced false clearances by 3.47 percentage points from the calibrated single-frame region baseline. The paired street bootstrap interval was −5.88 to −1.80 points. The fixed-position history obtained a lower point estimate than motion projection. Its advantage over motion projection was uncertain across the three streets. [Held-out scores](../evidence/vision_clearance_results.json), [fitted model](../evidence/vision_clearance_model.json)

| Method | Initial false clearances | Replication false clearances |
| --- | ---: | ---: |
| Existing bypass | 36.09% | 37.52% |
| Geometry | 37.14% | 38.70% |
| Single-view detectability | 36.24% | 37.53% |
| Calibrated region baseline | 36.24% | 37.09% |
| Motion-projected history | 32.77% | 34.43% |
| Fixed-position history | 31.60% | 34.61% |

The frozen model was replicated on six additional streets with 3,456 opportunities and 1,548 conflicts. The motion-projected variant reduced false clearances by 2.66 percentage points relative to the region baseline, with a paired bootstrap interval of −3.53 to −1.65 points. The fixed-position variant reduced them by 2.48 points, with an interval of −3.67 to −1.66 points. The motion-versus-fixed difference was −0.17 points with an interval of −1.58 to 0.82. Recent observations improved ranking in both studies. The contribution of propagating hypotheses backward through the camera history remains inconclusive. Initial and replication captures use the same simulator and evaluator. [Replication scores](../evidence/vision_clearance_replication.json), [risk–coverage figure](vision_clearance_risk_coverage.png)

Among 477 hazardous replay opportunities with uncensored visible exposure, 24 produced the qualifying track proxy in the observation period. The median delay was 5.37 seconds in those 24. The other opportunities include approaches that were visible for too little time, missed detections and associations outside the range tolerance. Overall, 750 of 774 hazards had no qualifying track by the cutoff. The values describe this stepped replay and its truth criteria. They incorporate the observation schedule as well as detector performance. The clearance query took 0.72 ms at the 95th percentile on the frozen-observation audit. The detector took about 71 ms for full frame and 139 ms with the extra crop at the same percentile on the original images. [Held-out scores](../evidence/vision_clearance_results.json)

Every holdout maneuver had a potential oncoming approach through a junction the clearance model could not assess. The live state was therefore unknown or occupied throughout both sets. The ranking comparison measures whether the camera score can prioritize straight-road opportunities within the benchmark. The numbers are unsuitable as deployment probabilities. The missing junction evidence, the controlled conflict prevalence and the high residual false-clearance rate make a live safety improvement a separate claim requiring separate evidence.

## Real-image detector diagnostic

The same YOLOv8n weights were checked on 403 selected vehicle annotations from 158 sampled left-camera frames in KITTI Raw drives 0005, 0011 and 0018. At 40–70 m, full-frame detection matched 57 of 134 annotations at 0.5 IoU. The full-frame plus crop variant matched 103 of 134. Among partly occluded annotations in the same band, matches increased from 14 of 51 to 30 of 51. This supports the relevance of the extra crop to distant evidence. The diagnostic uses 3D tracklet projections for evaluation and does not measure real-world pass clearance. [Diagnostic counts](../evidence/vision_clearance_kitti.json), [KITTI Raw data](https://www.cvlibs.net/datasets/kitti/raw_data.php)

## Closed-loop simulation

| Gazebo run | Outcome | Clearance decisions |
| --- | --- | --- |
| Stationary barricade with legacy control | Reached the workshop | Existing bypass exercised |
| Oncoming traffic with shadow logging | Reached the workshop | 14 occupied, one unknown where the baseline approved |
| Oncoming traffic with the strict gate | Waited until the trial timeout | 14 occupied, 200 unknown due to the unchecked junction approach |

The evaluator reported zero simulated overlaps and zero actuation guard interventions in all three runs. The shadow and gated cases demonstrate the live integration and the cost of abstaining when a junction lies within the oncoming reach. They do not estimate a relative collision rate. [Live score summaries](../evidence/vision_clearance_gazebo.json), [shadow camera recording](https://github.com/AshwinderPalSingh/Edge-AI-and-Data-Centre-Vision-project/releases/download/v1.0.0/clearance-live-shadow-driver.mp4), [gated camera recording](https://github.com/AshwinderPalSingh/Edge-AI-and-Data-Centre-Vision-project/releases/download/v1.0.0/clearance-live-gate-driver.mp4)

## Related work

Andersen et al. established visibility-aware overtaking with planning under occlusion. Calibrated region occupancy queries already estimate the probability that a proposed region is empty. OnCue controls the timing of physical exposure in occlusion scenarios. The narrow contribution tested here is the incremental value of modeling how recently a hypothesized oncoming vehicle could have produced a usable track in the camera. [Overtaking with visibility maximization](https://dspace.mit.edu/entities/publication/261f44c6-41b7-405c-b1a6-be54469f2512), [Calibrating Perception Uncertainty](https://arxiv.org/html/2211.04340v2), [OnCue](https://arxiv.org/abs/2611.33439)

## Reproduce

From the `leftdrive` directory, with the dependencies, assets and packages set up as described in [README](../README.md), run the capture and replay sequentially. Use a fresh capture output directory. A working Gazebo render display is required for capture. The scoring step uses the saved images and runs without Gazebo.

```bash
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-select leftdrive_ros
source install/setup.bash
export ROS_DOMAIN_ID=66 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
/usr/bin/python3 scripts/test_clearance.py
/usr/bin/python3 scripts/capture_clearance.py runs/clearance-rgb --port 11572
/usr/bin/python3 scripts/benchmark_clearance.py runs/clearance-rgb runs/clearance-study
```

Use the same frozen weights and model for the independent replication. The scorer checks that the replication streets were absent from the initial dataset, including opposite travel directions.

```bash
/usr/bin/python3 scripts/capture_clearance.py runs/clearance-rgb-replication --port 11573 --replication
/usr/bin/python3 scripts/benchmark_clearance.py runs/clearance-rgb-replication runs/clearance-replication \
  --frozen-model runs/clearance-study/model.json
/usr/bin/python3 scripts/plot_clearance.py runs/clearance-study/results.json \
  runs/clearance-replication/results.json runs/clearance-study/risk-coverage.png
```

The frozen observation archives contain detector outputs, road observations and evaluator labels from the rendered images. They support reproducing the ranking, fitted coefficients and counts with NumPy and OpenCV. Timing measurements for the detector come from the original image inference. [Initial observations](../evidence/vision_clearance_observations.json.gz), [replication observations](../evidence/vision_clearance_replication_observations.json.gz)

```bash
/usr/bin/python3 scripts/benchmark_clearance.py evidence/vision_clearance_observations.json.gz runs/clearance-audit
/usr/bin/python3 scripts/benchmark_clearance.py evidence/vision_clearance_replication_observations.json.gz \
  runs/clearance-audit-replication --frozen-model runs/clearance-audit/model.json
```

The scorer saves the fitted model, held-out results, all calibration and test decisions, and the detector cache. The result includes a hash of the fitted parameters and a hash of the capture scene manifest. To inspect live outputs, run one of the launches below. Pass `clearance_model:=/absolute/path/to/model.json` to use a freshly fitted model.

```bash
./scripts/rover.sh clearance_mode:=shadow
./scripts/run.sh scenario:=city_oncoming start:=market-entry destination:=workshop \
  clearance_mode:=legacy output:=runs/camera-clearance-baseline gui:=false
./scripts/run.sh scenario:=city_oncoming start:=market-entry destination:=workshop \
  clearance_mode:=gate output:=runs/camera-clearance-gated gui:=false
```

The separate detector diagnostic downloads calibration and tracklets from KITTI Raw and reads only selected left RGB frames from the official archives. It reports detection recall at 0.5 IoU across distance and occlusion strata. This tests the detector's range dependence on real images. The Gazebo clearance result also depends on the pose and junction models, which require their own external validation. [KITTI Raw data](https://www.cvlibs.net/datasets/kitti/raw_data.php)

```bash
/usr/bin/python3 scripts/kitti_detector_check.py runs/clearance-study/kitti.json
```
