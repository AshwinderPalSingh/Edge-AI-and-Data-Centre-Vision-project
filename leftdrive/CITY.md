# City-wide destination navigation

The earlier demo used two predefined mission corridors. The city mode constructs a directed lane graph from the downloaded CitySim street geometry. The ego vehicle determines its starting road from RGB-visible landmarks and computes a route to the requested destination. It recalculates the route when it observes a blocked street or a relevant restriction. The camera controller receives a static road and landmark map, the destination request and the latest image observations. The map contains no traffic locations, scenario flags, sign labels or preselected mission route.

The connected grid spans 155 m east to west and 200 m north to south. It has 20 usable junctions and 62 directed lane connections across the original inner streets. The outer parallel service road is outside the routable grid. Painted lane-center landmarks and roadside visual junction plates are installed across the network. Those are localization infrastructure. Removing them would require an alternative such as natural-feature map localization.

## Run it

Build and fetch the pinned assets using the [workspace README](README.md). From `leftdrive`, use a fresh output folder for each run.

```bash
./scripts/rover.sh
```

This opens Gazebo and RViz. In RViz, select **2D Goal Pose**, then click and drag on the lane where the rover should stop. Dragging sets the RViz arrow. The rover uses the clicked position and snaps it to the nearest valid lane approach, so click the side you want it to reach. The rover waits for your first goal and accepts new goals as it drives. Zoom with the scroll wheel and pan with the middle mouse button.

**Front RGB** shows unannotated frames on a dedicated reliable stream. It updates independently of the planner, including when the rover is stopped. **Camera decisions** shows the camera capture time, Project 1 sign class, committed sign action, speed cap, estimated traffic gap and the applicable traffic light. At arrival, **GOAL REACHED** replaces the route status and the sign overlay clears. The map shows the route in blue, the local steering path in green, and camera-observed closures in red. The annotated view updates when inference completes.

Add `record:=true` to save the driver and raw camera videos during a live session. The default interactive launch still saves trajectory and decision logs. Closing RViz ends the interactive session.

If Gazebo reports that port 11460 is in use, check the existing LeftDrive RViz window. Use that window to set a goal, or close it before launching a fresh session.

Use `./scripts/rover.sh scenario:=city_recovery start:=market` to try the full closure. Pick a road toward Northeast Logistics from the Market Square start. The rover can use the marked turnaround bay if its camera confirms the closures and the bay corridor. If it cannot see a safe recovery path, it stops and waits. Both `city_rover` and `city_recovery` include the bay. The recovery test uses the expanded sign layout from its recorded trial.

For a cross-town run with a preset destination:

```bash
./scripts/run.sh scenario:=city_open start:=depot destination:=northeast \
  output:=runs/city-visit gui:=true timeout:=320.
```

The names `depot`, `northeast`, `market-entry`, `market`, `library`, `harbour`, `workshop`, `south`, `east`, and `west` identify marked addresses. A point such as `destination:='108.15,84'` snaps to the nearest mapped lane arrival spot within 6 m. The selected arrival is written to the scenario log. An arbitrary coordinate on a building or outside the network is rejected.

With `batch:=false`, the launcher keeps the driver and simulator active after each arrival. The recording continues until the configured wall-clock timeout, or until you stop the launch with Ctrl+C. ROS domain 54 is the default for `run.sh`. Send a new target through the driver's destination topic.

```bash
source /opt/ros/humble/setup.bash
ROS_DOMAIN_ID=54 ros2 topic pub --once /leftdrive/destination std_msgs/msg/String "{data: 'library'}"
```

| Case | Command from `leftdrive` |
|---|---|
| Left detour around the closed east road | `./scripts/run.sh scenario:=city_closure start:=market destination:=northeast output:=runs/city-left gui:=true timeout:=260.` |
| Right detour when the east and north roads are closed | `./scripts/run.sh scenario:=city_right start:=market destination:=northeast output:=runs/city-right gui:=true timeout:=300.` |
| Local bypass of a parked car on a marked straight road | `./scripts/run.sh scenario:=city_bypass start:=market-entry destination:=workshop output:=runs/city-pass gui:=true timeout:=170.` |
| Pass a stationary barricade with the other lane open | `./scripts/run.sh scenario:=city_static_pass start:=market-entry destination:=workshop output:=runs/static-pass gui:=true timeout:=155.` |
| Wait for oncoming traffic, then pass a parked car | `./scripts/run.sh scenario:=city_oncoming start:=market-entry destination:=workshop output:=runs/city-oncoming gui:=true timeout:=155.` |
| Use a marked turnaround for a blockage in the current lane | `./scripts/run.sh scenario:=city_lane_recovery start:=market destination:=workshop output:=runs/city-lane-turn gui:=true timeout:=205.` |
| Turn around when stationary barricades block both lanes | `./scripts/run.sh scenario:=city_full_block start:=market destination:=workshop output:=runs/full-block-turn gui:=true timeout:=210.` |
| Stop when the available exits are blocked | `./scripts/run.sh scenario:=city_blocked start:=market destination:=northeast output:=runs/city-stop gui:=true timeout:=160.` |

The launch viewer can follow the `ego` model through the world. Each run writes a driver view, raw camera recording, camera observations and decisions, an independent truth trajectory, and `result.json`. The old Parcel Bay scenarios remain runnable under their original names.

## Signs and traffic

The default rover scene has eight moving cars as well as the parked car and work-zone barriers. Its 23 roadside signs mark speed changes at corridor entrances, STOP and yield approaches at unsignalized junctions, and warnings and no-entry boards at work-zone closures. Traffic lights at A1, B2 and D2 alternate the two road axes with amber and all-red intervals. The simulated background cars respond to those phases alongside their existing traffic-following behavior.

The driver map contains signal-head coordinates and stop-line offsets. The camera supplies the phase. The rover reads lamp colors from RGB, projects the relevant head into the image, and checks that the bright color falls in the correct slot. It brakes for red, unreadable signals and amber when it can stop before the line. A late amber can clear the junction if the rover had fresh green evidence and has already entered its braking dilemma zone. Two recent green observations are required to proceed from a stop. Live blocked routes are rechecked as temporary traffic clears.

Use this short trial to reproduce the northbound A1 red-to-green behavior. The evaluator uses simulator lamp poses and the rover's true front bumper to score stop-line crossings. That information stays outside the driver.

```bash
./scripts/run.sh scenario:=city_signals start:=depot destination:=-25,-43.15 \
  output:=runs/signal-check rviz:=true gui:=true timeout:=130.
```

The city policy uses Project 1's original 43-class output. It has semantic mappings for all 43 IDs. The city scenes install a subset of speed limits, STOP, yield, priority-road, no-entry, mandatory-direction, keep-left/right and caution signs. Formerly flat illustrative speed digits and arrows gave weak classifier results. The city renderer uses [standard German sign faces](src/leftdrive_ros/leftdrive_ros/sign_faces/SOURCES.md) for the available limit and mandatory-direction assets.

- Speed limits cap the request in metres per second until another applicable limit or an end-of-limit sign changes it. Cruise is capped at 22.7 km/h, so a 20 km/h sign can bind. A 30 or 50 km/h limit does not increase the cruise cap.
- STOP requires braking and a stationary dwell. A detected painted stop bar refines the stop point if it agrees with the sign approach. Yield reduces speed and gives way to camera-tracked cross traffic.
- Applicable mandatory-turn signs restrict graph transitions. No-entry and vehicle prohibitions can close visible outgoing edges. No-passing applies to the local bypass policy. Warning classes use a lower speed. Keep-side signs shift the look-ahead inside the road margin. Vehicle-specific truck signs are recognized for interpretation but do not restrict this passenger vehicle. A roundabout sign without a modeled roundabout causes the driver to wait.
- YOLOv8n supplies vehicle boxes, whose ground projection and temporal tracks estimate gap, movement and crossing risk. Orange work-zone barricades are tracked by their visible shape and colour. A persistent obstacle on an outgoing street can remove that directed edge from the route search.
- On a marked straight, the rover can pass one stationary obstacle in the opposing lane when camera observations support a clear corridor and there is room to merge back before the next junction. Static obstructions aligned across both lanes trigger a search for a marked turnaround. The rover waits when it has insufficient clearance for either recovery. The actuator reports overlap-prevention interventions to the evaluator.
- Gazebo advances the background cars along continuous loop paths on physics ticks and ramps their speed when they approach occupied space. The ego driver obtains their location and motion through the same RGB stream.

The project remains a kinematic simulation with instrumented roads. The lamp detector was tuned for the simulated three-aspect heads. Deployment would need validation against real heads, glare, weather, occlusion, and different camera intrinsics and braking responses. One forward camera leaves rear and side blind spots. A safety claim for unrestricted streets would also require natural-feature localization, independent side/rear coverage or explicit visibility rules, and a larger evaluation of traffic and vulnerable road users.

## Verified runs

With one stationary barricade, the rover passed in the open opposing lane and merged back left before the junction. With both lanes barricaded, it detected both obstructions, made one U-turn in the marked bay, and reached the goal via another route. Both runs finished with zero footprint overlaps and zero contact-guard interventions. The restored default sign layout also completed a STOP dwell on its drive to West Library. [Barricade pass](https://github.com/AshwinderPalSingh/Edge-AI-and-Data-Centre-Vision-project/releases/download/v1.0.0/static-barricade-pass.mp4) · [Full-road closure](https://github.com/AshwinderPalSingh/Edge-AI-and-Data-Centre-Vision-project/releases/download/v1.0.0/two-lane-blockage.mp4) · [Restored signs drive](evidence/recovery/restored-signs-goal.json).

The recovery cases exercised passing after an oncoming car cleared, turning around for a same-lane blockage, and replaying the originally stalled goal. All three runs arrived with zero overlaps or contact-guard interventions. An extended traffic-only run confirmed that all eight moving actors kept circulating. [Recovery tests and novelty analysis](evaluation/OBSTACLE_RECOVERY_RESEARCH.md).

The camera clearance assessment appears in the RViz **Camera decisions** panel when the rover considers a pass. The default `clearance_mode:=shadow` records the assessment beside the existing pass decision. `clearance_mode:=gate` requires clearance evidence before initiating a pass, and `clearance_mode:=legacy` runs the baseline. [Camera method, evidence and reproduction commands](evaluation/CAMERA_CLEARANCE_STUDY.md)

The reduced sign layout was tested with the previously clicked goal `110.273,92.447`. The rover completed its STOP-sign dwell, crossed A1 on green, and reached the snapped goal within 1.37 m. The evaluator recorded zero overlaps and zero contact-guard interventions. [Goal replay score](evidence/rover/relevant-signs-goal.json).

In the A1 signal trial, the true front bumper waited 0.86 m behind the stop line and crossed on green. The goal was reached with no footprint overlaps. With Gazebo and RViz open during the denser-traffic drive, the preview delivered 48 different, correctly ordered RGB frames in 3.92 seconds of simulation. [Light trial video](https://github.com/AshwinderPalSingh/Edge-AI-and-Data-Centre-Vision-project/releases/download/v1.0.0/red-to-green.mp4) · [Stop-line score](evidence/signals/red-to-green.json) · [RGB preview check](evidence/signals/rviz-front-rgb.json).

The earlier reported stop was traced to a straight-only sign on the eastbound approach to a T-junction without a straight exit. The sign was moved to an approach with a straight exit. Scenario generation now checks that every mandatory-direction sign permits at least one built exit. [Original blocked decision](evidence/signals/reported-stop.json).

The same clicked coordinates, `86.325,98.890`, were replayed with eight moving cars and both viewers open. The rover took the C3 closure detour, braked for amber at D2, held 0.81 m behind its stop line on red, and crossed both signalized junctions on green. It traveled 442.9 m and reached the snapped goal within 0.69 m with zero overlaps and zero contact-guard interventions. [Replay score](evidence/signals/replayed-goal.json).

The rover recovery trial started at Market Square and reached Central Workshop after detecting barricades on all three forward exits, making a forward U-turn and replanning through the previous junction. It traveled 310.5 m, arrived within 0.2 m of the goal and recorded zero footprint overlaps or guard interventions. It also completed a STOP dwell on the alternate route. [Recovery video](https://github.com/AshwinderPalSingh/Edge-AI-and-Data-Centre-Vision-project/releases/download/v1.0.0/turnaround.mp4) · [Score](evidence/rover/turnaround.json).

Both cruising background cars in the earlier recovery trial changed position in all 190 consecutive pose samples in a ten-second test window. The largest sampled displacement was 0.177 m. [Earlier traffic movement and sign placement checks](evidence/rover/traffic-and-signs.json).

An RViz goal clicked on a northbound lane started the waiting rover and ended in a stop within 1 m of the selected point. The trial recorded a 7.07 m closest following gap, with zero overlaps or guard interventions. [Goal message](evidence/rover/rviz-click.yaml) · [Score](evidence/rover/rviz-goal.json).

The earlier city scenario checks remain available below.

| Case | Outcome | Evidence |
|---|---|---|
| Southwest depot to northeast logistics | Reached the destination after 324.2 m. All three traffic cars moved, and the nearest measured following gap was 7.07 m. | [Video](https://github.com/AshwinderPalSingh/Edge-AI-and-Data-Centre-Vision-project/releases/download/v1.0.0/cross-town.mp4) · [Score](evidence/city/cross-town.json) |
| East street blocked | Replanned through a left turn and arrived after 214.9 m. | [Video](https://github.com/AshwinderPalSingh/Edge-AI-and-Data-Centre-Vision-project/releases/download/v1.0.0/left-detour.mp4) · [Score](evidence/city/left-detour.json) |
| East and north streets blocked | Replanned through a right turn and arrived after 325.3 m. | [Video](https://github.com/AshwinderPalSingh/Edge-AI-and-Data-Centre-Vision-project/releases/download/v1.0.0/right-detour.mp4) · [Score](evidence/city/right-detour.json) |
| Stalled car on a marked straight | Used the opposing lane to pass, returned to the left lane and arrived. | [Video](https://github.com/AshwinderPalSingh/Edge-AI-and-Data-Centre-Vision-project/releases/download/v1.0.0/local-bypass.mp4) · [Score](evidence/city/local-bypass.json) |
| All useful exits blocked | Stopped in a blocked state. | [Video](https://github.com/AshwinderPalSingh/Edge-AI-and-Data-Centre-Vision-project/releases/download/v1.0.0/all-blocked.mp4) · [Score](evidence/city/all-blocked.json) |
| Numeric coordinate `-46.85,-71` | Reached the requested point within 0.53 m. | [Score](evidence/city/coordinate.json) |
| New destination during a Gazebo GUI session | Arrived at both requested points after a new destination was published between the stops. | [Video](https://github.com/AshwinderPalSingh/Edge-AI-and-Data-Centre-Vision-project/releases/download/v1.0.0/live-destination.mp4) · [Score](evidence/city/live-destination.json) |

All seven runs recorded zero body overlaps and zero guard interventions. A separate forced-command test verified that the actuation guard blocked a 3 m/s command into a parked car. [Contact guard result](evidence/city/contact-guard.json).

The verified Project 1 detections covered STOP, yield, three speed limits, straight-only and keep-right. The cross-town run included two stationary STOP dwells, and the speed-limit check measured a maximum command of 20.0 km/h while the 20 km/h rule applied. The remaining class mappings still need closed-loop verification. [Driving checks](evidence/city/driving-checks.json) · [Recorded routes](evidence/city/routes.png).

The runtime driver and perception subscribers were inspected during the live test. Their inputs are the simulation clock, the RGB image stream, camera-derived observations, and the user destination command. [ROS subscription audit](evidence/city/ros-subscriptions.txt).

[City research candidate and ablation](evaluation/CITY_RESEARCH.md).
