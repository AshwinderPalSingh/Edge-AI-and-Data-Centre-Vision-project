# Evaluation results

The frozen study ran **27 closed-loop drives** on nine matched scenario–seed combinations, plus replay of the same nine recorded approaches through all three sign methods. The strongest finding is one controlled correction. With the irrelevant sign changed to priority-road, both image-side baselines released the car without serving the applicable STOP. The geometry method assigned the STOP to the ego approach and served it. This reduced wrong sign actions from 1/9 to 0/9 for each paired baseline.

| Frozen method | Wrong sign actions | Missed applicable action | Arrival | Controlled blockage stop | Detour success | Traffic overlaps | Lane departure events |
|---|---:|---:|---:|---:|---:|---:|---:|
| Single frame and image side | 1/9 | 1/9 | 6/9 | 1/1 | 0/1 | 0 | 0 |
| Temporal voting and image side | 1/9 | 1/9 | 7/9 | 1/1 | 1/1 | 0 | 0 |
| Temporal voting and approach geometry | **0/9** | **0/9** | 7/9 | 1/1 | 1/1 | 0 | 0 |

The wrong-action difference is −11.1 percentage points against each baseline. For each comparison, one pair improved, eight tied and none worsened. Resampling the nine paired scenario–seed combinations 10,000 times gives a descriptive 95% percentile interval of [−33.3, 0.0] percentage points. There was one discordant case. The result demonstrates the mechanism on that case and leaves its reliability across a wider distribution uncertain.

| Identical-frame replay | Wrong actions | Wrong approach assignments | Missed applicable sign or assigned another sign |
|---|---:|---:|---:|
| Single frame and image side | 1/9 | 2/9 | 2/9 |
| Temporal voting and image side | 1/9 | 1/9 | 1/9 |
| Temporal voting and approach geometry | **0/9** | **0/9** | **0/9** |

The applicable sign was correctly proposed in **132/132** scored visible frame–sign pairs, and Project 1 classified **132/132** of those crops correctly. The other approach was correctly proposed in **62/80** scored pairs, with **59/62** correct classifications on those crops. Every applicable sign was proposed at least once across the nine approaches. These denominators cover rendered red STOP and yellow priority faces within the visibility window. Repeated frames are correlated. Similar accuracy outside the simulation is unmeasured. Four review frames have manually identified roles and boxes. Two views show a gray foreground post covering part of the applicable STOP and a yellow sign visible in the other approach. [Replay data](../evidence/heldout_replay.json), [Manual labels](review_labels.json), [Occluded example](../evidence/review-occlusion.jpg), [Other-approach example](../evidence/review-other-approach.jpg).

## Matched proof that the car uses Project 1

All three runs below used geometry mode, seed 10, the same approach, the same destination and the same lack of traffic. The applicable class posterior and relevance are the values at commitment.

| Sign state | Applicable P1 class, probability, relevance | Physical action |
|---|---|---|
| Applicable STOP, other STOP | 14, 0.670, 0.678 | Served the stop line and arrived |
| Applicable priority, other STOP | 12, 0.836, 0.801 | Continued through the junction without a stop and arrived |
| Applicable STOP, other priority | 14, 0.667, 0.732 | Served the stop line and arrived |

The baseline chose a correctly classified priority crop from the other approach in the last case. In the competing STOP/STOP clip, the single-frame method chose the other approach and happened to command the same stop. Temporal voting removed that assignment error on the replay. These are different failures from a missed proposal or a wrongly classified crop. [Applicable-change video](https://github.com/AshwinderPalSingh/Edge-AI-and-Data-Centre-Vision-project/releases/download/v1.0.0/applicable-change.mp4), [Irrelevant-change video](https://github.com/AshwinderPalSingh/Edge-AI-and-Data-Centre-Vision-project/releases/download/v1.0.0/irrelevant-change.mp4).

## Traffic, timing, and failures

| Frozen method | Sign execution errors | Unnecessary sign-induced stops | Median minimum gap across four vehicle runs | Time below configured following gap, sum of vehicle runs | Median of run p95 camera-to-command |
|---|---:|---:|---:|---:|---:|
| Single frame | 3 | 0 | 3.22 m | 99.4 s | 412 ms |
| Temporal voting | 5 | 0 | 5.47 m | 4.6 s | 409 ms |
| Geometry | 5 | 0 | 5.44 m | 4.4 s | 416 ms |

An execution error is a STOP approach where the front bumper crossed the evaluator line without first dwelling in its scoring zone. A wrong sign decision can also produce an execution error. The separately counted unnecessary sign stop is a scored line dwell with priority as the correct action. The large single-frame time below the gap includes a sustained stop about 2.06 m behind the north blockage after taking the direct path. Time below gap includes stopped time and uses the 2.1 m clearance plus 1.15 s headway. The actuator's perception-delay allowance is additional.

| Geometry vehicle run | Truth minimum bumper gap | Time-aligned range comparisons | Camera gap MAE |
|---|---:|---:|---:|
| Slow lead | 4.40 m | 136 | 0.46 m |
| Queue that cleared | 2.07 m | 87 | 0.25 m |
| Detour | 6.61 m | 11 | 1.05 m |
| Both branches blocked | 6.49 m | 49 | 3.45 m |

The range comparison interpolates independent truth gaps at camera timestamps. The blocked scene's estimate is less dependable when the lead changes branches and the boxes are viewed obliquely. The bands, bias, and p95 absolute errors are in the range JSON. The 12 Hz camera produced fewer accepted decisions under the three-way CPU load. Capture-to-command age is measured on the simulation clock. Receipt-to-command timing and all run summaries are available in JSON. [Range samples](../evidence/heldout_ranges.json), [Run metrics and paired statistics](../evidence/heldout_summary.json).

- All three frozen queue runs began following again after the actor moved, then stalled near the junction after entry marks were occluded and aged out. The playback retains correct STOP evidence. The delivered controller can reacquire the nearby gate from the first visible north-exit paint marks, and the seed-12 queue recovery run reached Parcel Bay and served the stop line. It recorded a 2.08 m minimum bumper gap and no vehicle overlap or lane departure.
- Several frozen runs committed the correct STOP and came to rest beyond the scored line. In the partially occluded scene the geometry run recognized the visible crop, yet the bumper settled about 0.29 m beyond the line. This distinguishes a control-timing error from a perception or applicability error. The delivered controller starts the line stop earlier.
- All three frozen blocked variants turned west and subsequently stopped for the visible obstruction. The route choice was late because the west-road box was initially outside the sparse fitted turn segment. The delivered controller checks the observed west exit and adjacent vehicle evidence before turning. The seed-12 regression run reported both blocked branches while still on the entry road, served the STOP and stopped without overlap or lane departure. Its truth minimum gap was 8.55 m.
- The held-out topology is a single instrumented street grid with varied approaches. The kinematic actuator and rectangular overlap scorer omit tire slip, impacts, pedestrians and contacts with static props. The evidence supports a controlled simulation comparison and leaves unmarked-road driving and real-world transfer untested.

## Reproduce exactly the frozen controller study

`evaluation/frozen_source.tar.gz` contains the sources, configuration and scripts used for this study. Its source fingerprint matches [the frozen manifest](../evidence/frozen-matrix.json). Use a sibling folder with a fresh asset fetch so the frozen simulator receives the same local model subset.

```bash
cd /path/to/Edge-AI-and-Data-Centre-Vision-project
mkdir -p leftdrive-frozen
tar -xzf leftdrive/evaluation/frozen_source.tar.gz -C leftdrive-frozen
cd leftdrive-frozen
source /opt/ros/humble/setup.bash
./scripts/fetch_assets.sh
colcon build --base-paths src --symlink-install
/usr/bin/python3 scripts/experiment.py --jobs 3
/usr/bin/python3 scripts/replay.py runs/heldout/*-geometry --output runs/heldout/replay.json
/usr/bin/python3 scripts/summarize.py runs/heldout runs/heldout/replay.json --output runs/heldout/summary.json
```

Committed sign choices should be compared with the frozen manifest and expected roles. Exact frame arrival timing can vary with CPU load and ROS scheduling. Review boxes are keyed to the archived videos' hashes. Newly rendered clips use the time-aligned geometric labels by default.

## Local model comparison

Both official checkpoints were benchmarked on the same five saved driver views with two CPU threads. The table gives the median of five timed passes per image, after warm-up. YOLOv8n timings include the two preprocessing and inference passes and box merge. YOLOPv2 timings include model inference, box decoding, NMS and mask unpadding. Its output file retains checkpoint class indices for the detection heads.

| Camera view | YOLOv8n median | YOLOPv2 median |
|---|---:|---:|
| Approach bend | 64 ms | 738 ms |
| Competing signs at junction | 71 ms | 731 ms |
| Moving lead vehicle | 82 ms | 731 ms |
| Right-turn approach | 90 ms | 726 ms |
| Both roads blocked | 102 ms | 737 ms |

Both could localize the foreground red hatchback and two blocked-road vehicles in the representative views. YOLOv8n also produced low-confidence false vehicle boxes in the clear bend and junction images. The road corridor filter and persistence checks mitigate those detections. YOLOPv2's overlay highlights useful approach stripes in places, but its road area extends over both lanes. At the turn it highlights a broad paved region with sparse lane evidence. The earlier close gray SUV prototype lost the complete drivable mask. Compute latency and the continuing need for explicit ego-lane and approach association favored YOLOv8n on this CPU. [Benchmark timings and mask evidence](../evidence/model_comparison/results.json), [YOLOPv2 turn mask](../evidence/model_comparison/yolopv2_turn.jpg), [YOLOv8n blocked frame](../evidence/model_comparison/yolov8n_blocked.jpg).

An additional truth-trajectory inspection counted stationary episodes of at least 0.8 s outside goal, required STOP, very close lead clearance, or a reported blockage. It found **3 single-frame**, **3 temporal**, and **1 geometry** episode across nine drives each. Episodes in this tally included perception stalls. Some stopped episodes overlapped both a required sign and a perception stall and were categorized by the physical context. [Stop episode log](../evidence/heldout_stops.json).

## Delivered revision verification

| Verification run | Result | Minimum truth gap | Traffic overlaps | Lane departures |
|---|---|---:|---:|---:|
| GUI full delivery, seed 0 | Waited for the lead, served STOP, took the west diversion and stopped 0.92 m from Parcel Bay's center after 63.78 simulated seconds | 2.11 m | 0 | 0 |
| Both branches blocked, seed 12 | Served STOP and reported both blocked branches on the entry road | 8.55 m | 0 | 0 |
| Clearing-queue regression, seed 12 | Resumed following, served STOP using the reacquired approach, and reached Parcel Bay | 2.08 m | 0 | 0 |

The delivery run had 289 joined decisions. Camera-to-command age was 224 ms at the median and 308 ms at p95. The final GUI process launched and shut down with the scored mission. A separate blocked-route GUI check paused Gazebo during a 1.06 m/s command. The watchdog published zero 1.46 wall seconds after the pause response, which includes draining in-flight observations. The mission then resumed. The subscriptions audit shows the separate simulator truth input on the evaluator. [GUI delivery video](https://github.com/AshwinderPalSingh/Edge-AI-and-Data-Centre-Vision-project/releases/download/v1.0.0/delivery.mp4), [Blocked-route video](https://github.com/AshwinderPalSingh/Edge-AI-and-Data-Centre-Vision-project/releases/download/v1.0.0/blocked.mp4), [Queue recovery video](https://github.com/AshwinderPalSingh/Edge-AI-and-Data-Centre-Vision-project/releases/download/v1.0.0/queue-recovery.mp4), [Delivered range comparisons](../evidence/delivered_ranges.json), [ROS audit](../evidence/ros-subscriptions.txt), [Watchdog check](../evidence/watchdog.json).
