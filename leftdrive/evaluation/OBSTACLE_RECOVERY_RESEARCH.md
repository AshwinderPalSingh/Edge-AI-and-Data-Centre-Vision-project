# Novelty analysis of camera-based obstacle recovery

The rover can pass a stationary car when it has enough space and a visible gap in the opposing lane. When the current lane is blocked before a marked turnaround bay, it can turn around and replan. These behaviors and simulator traffic coordination are engineering contributions. The available tests support their operation in staged scenes. A publishable research claim remains open.

## What the reported stop exposed

The reported run stopped on A2 → B2 behind a parked car just 13 m before the B2 junction. At the stop, the estimated rear axle was about 6.4 m behind the detected car. That left too little room for the rover’s lateral shift and return before the signalized junction. A second failure affected background traffic. Cars with intersecting paths occupied parts of B2 while waiting for each other to move. Three moving actors changed position by less than 1 mm in a 100-second sampled window. [Reported stop and actor positions](../evidence/recovery/reported-stop.json)

The default scene now puts the parking obstruction mid-block on B2 → C2. The reported coordinates are replayed separately to test network recovery. The isolated oncoming-traffic trial tests the passing behavior with an active opposing vehicle. The turnaround trial leaves a parked car farther ahead in the same lane as the marked bay so the rover must use the bay to escape. Traffic loops reject accidental U-turns and use simulator-side junction access checks to keep actors from entering without a clear exit. The rover’s planner continues to use its front RGB feed and the existing lane map.

## Verification

| Scenario | Outcome |
|---|---|
| Repeat the clicked goal `59.470,43.093` in the updated city | The rover passed the relocated mid-block obstacle and arrived 0.31 m from the snapped goal. It crossed three signals on green. [Replay score](../evidence/recovery/replayed-goal.json) |
| Parked car with oncoming traffic | The rover stayed in its lane as the oncoming car passed, moved into the opposing lane when it was clear, merged back, and reached Central Workshop. The minimum sampled centre-to-centre separation from the oncoming car was 3.69 m. The rover briefly delayed again when its projected obstacle tracks made the clearance uncertain. [Video](https://github.com/AshwinderPalSingh/Edge-AI-and-Data-Centre-Vision-project/releases/download/v1.0.0/oncoming-pass.mp4) · [Score](../evidence/recovery/oncoming-pass.json) · [Separation trace](../evidence/recovery/oncoming-separation.json) |
| Same-lane blockage before a marked turnaround | The rover turned around once and reached Central Workshop via an alternate route. [Video](https://github.com/AshwinderPalSingh/Edge-AI-and-Data-Centre-Vision-project/releases/download/v1.0.0/same-lane-turnaround.mp4) · [Score](../evidence/recovery/same-lane-turnaround.json) |
| Extended traffic flow with the ego removed | All eight actors advanced during the last 95 seconds of a run through simulation time 395 s. The longest sampled stationary interval across actors was 17.6 s. [Actor motion summary](../evidence/recovery/traffic-flow.json) |

All three rover missions scored zero footprint overlaps and zero contact-guard interventions. The clicked-goal replay uses the revised obstacle location and traffic routes. It demonstrates recovery in the updated network. A same-layout ablation would be needed to isolate the effect of the planner change. The simulator grants one actor at a time a junction reservation, which limits capacity. The traffic-only check measures whether vehicles keep circulating under that model.

## Prior work and overlap

| Work | What it already demonstrates | Consequence for this project |
|---|---|---|
| Leonard et al., *A Perception-Driven Autonomous Urban Vehicle* | The Talos vehicle queued behind a slow vehicle, initiated passing for a persistent stationary obstacle, and replanned around blockages. The authors reported failures when slow traffic was mistaken for a stationary obstacle. | Waiting briefly to classify a blockage, passing, and alternate route search are established. [Primary paper](https://april.eecs.umich.edu/pdfs/mitduc2009.pdf) |
| Andersen et al., *Trajectory Optimization and Situational Analysis Framework for Autonomous Overtaking with Visibility Maximization* | Simulated and physical overtaking with occlusion reasoning, a stopping or return decision, a decision deadline, and a visibility-aware trajectory. The paper identifies reverse or three-point recovery as outside the demonstrated framework. | Visibility checks, maintaining space, and a latest point to commit to an overtake overlap directly. The most important comparison is the explicit choice between preserving a pass and preserving an alternate route. [Paper record](https://dspace.mit.edu/entities/publication/261f44c6-41b7-405c-b1a6-be54469f2512) · [Full text](https://pure.tudelft.nl/ws/portalfiles/portal/101618280/Trajectory_Optimization_and_Situational_Analysis_Framework_for_Autonomous_Overtaking_With_Visibility_Maximization.pdf) |
| *Unified Semantic Reasoning and Planning for Autonomous Driving* | A matched simulator example detects a persistent in-lane blockage and changes route cost to trigger a local lane change. | Connecting visual blockage detection to global routing is established. [Primary paper](https://www.mdpi.com/1424-8220/26/18/5973) |
| Dresner and Stone, *A Multiagent Approach to Autonomous Intersection Management* | Vehicles reserve junction space with a simulator intersection manager and evaluate the resulting traffic flow. | Reserving a junction for a background car is a simulator improvement with established predecessors. [Primary paper and publication record](https://www.cs.utexas.edu/~pstone/Papers/bib2html/b2hd-JAIR08-dresner.html) |
| Jia et al., *Bench2Drive* | Closed-loop simulation scenarios include overtaking and detours across towns and weather conditions. | A simulation with passing and detours is an evaluation platform. A new benchmark would need a distinct question, controls, and held-out cases. [Primary paper](https://arxiv.org/abs/2406.03877) |

This was a targeted comparison of primary work on blocked urban lanes, visibility-aware overtaking and junction coordination. Priority for the exact combined recovery policy below remains open. The earlier direction-sign study also found zero illegal turns in all three policies over 900 decision probes. That result supplies no measured improvement to carry over to the obstacle work. [Earlier sign study](CITY_RESEARCH.md).

## Strongest research candidate

**Where should a camera-only driver wait when moving forward would eliminate a future recovery option?**

For each candidate action, compute the last safe pose from which the rover can still begin it. Passing depends on steering geometry, obstacle extent, a usable return point before the junction, and an opposing-traffic gap. Turning around depends on whether the rover can still enter a mapped bay and whether the reverse route reaches the goal. A detour has a separate commitment point before the prior junction. The policy would preserve the action with the best expected recovery time subject to minimum visibility and stopping margins. When an opening is plausible, it would stop far enough back to exploit it. When the opening is unlikely and a legal alternate route remains available, it would take that route.

The current controller implements the simplest part of this idea. It starts reserving forward distance while a stopped vehicle is still far enough away to pass. It waits for opposing traffic and can use a marked bay for a same-lane blockage. It uses fixed thresholds. A publication would need calibrated uncertainty for the next usable gap, an explicit comparison of the remaining actions, and a matched evaluation. The key contribution to test is whether preserving a feasible **set of recovery actions** across the local and route planners helps in situations where a waiting position can rule out one of those actions.

## Experiment that could justify publication

1. Make matched runs with the same ego start, parked vehicle, goal, lighting and initial camera view. Vary hidden traffic timing, parked-vehicle range, and whether a usable bay or earlier detour exists. Include true congestion that later moves, blocked opposing lanes, an unavailable bay, and cases where all motion is unsafe.
2. Hold perception, speed limits and safety checks fixed. Compare ordinary following and retry, visibility-aware pass-and-wait, fixed-gap preservation from this build, and the proposed policy with calibrated gap timing and multiple recovery actions. Ablate the turnaround option and the clearance-time model separately.
3. Measure safe goal completions, stops that lose access to a later safe maneuver, recovery delay, minimum separation, opposing-lane exposure, and traffic-rule violations. Count collisions and contact-guard interventions separately. Use evaluation truth only to label opportunities and score outcomes. Report paired uncertainty intervals, results per scenario group, and the worst cases.
4. Freeze the thresholds before testing unseen geometry and traffic timings. Repeat in a simulator with a stronger traffic model or on a controlled course. Release scenario manifests and per-run traces so others can reproduce both successes and failures.

The claim should advance only if the policy reduces persistent blockage or delay relative to the visibility-aware baseline while maintaining safety on held-out cases. Otherwise, the work can support a reproducible analysis of which wait positions strand a front-camera vehicle.
