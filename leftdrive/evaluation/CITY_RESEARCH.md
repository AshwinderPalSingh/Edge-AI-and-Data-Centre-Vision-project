# Research candidate for the city navigation experiment

## Ask whether another look can change the legal exit

A classifier can be unsure whether a blue sign means **straight only** or **straight or right**. When the straight exit is visible, open and leads to the destination, that distinction need not delay the straight maneuver. If a stopped vehicle closes the straight exit, the same classifier uncertainty becomes consequential. The proposed experiment asks whether a driver can use this difference to decide when to slow down far enough to acquire a better view.

The decision would use the legal outgoing edges under each retained sign hypothesis, intersected with the edges that are reachable and clear under the current camera observations. It would choose a common safe maneuver when one advances the mission. If the feasible choice depends on the sign hypothesis, it would slow or creep within a pre-commitment envelope while acquiring new frames. A turn that would breach a plausible rule or whose corridor is unobserved stays unavailable. The experiment needs calibrated hypothesis coverage, a stated approach deadline, and independent truth for the selected rule and closure.

The current prototype implements the common-maneuver filter and compares it with top-1 and confidence abstention. It does not implement a calibrated expected-value-of-observation policy or establish a guarantee against an unretained interpretation.

## Closest mechanisms

| Primary work | What it already covers |
|---|---|
| Yang et al., *SignEye* | Links interpreted sign semantics to egocentric roads and lanes, then uses route graphs for guidance. Sign-to-approach association and route-aware interpretation are already established. [Paper](https://arxiv.org/abs/2411.11507) |
| Chang et al., *Driving by the Rules* | Benchmarks sign-rule and lane-centerline correspondence in vectorized maps, including rules whose effect changes with lane association. [CVPR paper](https://openaccess.thecvf.com/content/CVPR2025/papers/Chang_Driving_by_the_Rules_A_Benchmark_for_Integrating_Traffic_Sign_CVPR_2025_paper.pdf) |
| *To Sense or Not to Sense: Cost-Aware Uncertainty Reduction with Parley* | Uses a GTSRB subset and actively chooses classification uncertainty-reduction services in a grid-navigation task with a precomputed policy. Selective additional sensing under sign uncertainty is already covered. [Chapter](https://link.springer.com/chapter/10.1007/978-3-032-40108-3_6) |
| *Belief State Planning for Autonomous Driving* | Plans online under uncertain perception and interacting road users. Contingency planning over hypotheses is already covered. [Publication](https://publikationen.bibliothek.kit.edu/en/1000120841) |
| Safe Robotics Lab, *Safe Occlusion-aware Autonomous Driving* | Plans motion partly to expose occluded traffic and account for subsequent safe actions. Active motion to acquire information is already covered. [Project and primary publications](https://saferobotics.princeton.edu/research/occlusion-hybrid-game) |
| Maierhofer et al., *Formalization of Intersection Traffic Rules in Temporal Logic* | Encodes and monitors legal intersection behaviors, including signs, in a planner-compatible form. [Paper](https://mediatum.ub.tum.de/doc/1664592/uw2i3i5kwjh3w4ezek0qov5og.Maierhofer-2022-IV.pdf) |
| Smirnova et al., *TrafficSignBench* | Uses rule-centric procedural simulation and closed-loop compliance evaluation. A traffic-sign simulation benchmark is already established. [Preprint](https://arxiv.org/abs/2609.38463) |

The narrow question worth testing is whether **a dynamically blocked branch changes the value of resolving a visually ambiguous mandatory-direction sign**, with an intervention whose cost includes physical distance available before steering becomes irreversible. The reviewed work does not establish priority for that exact experiment. A publication claim would need stronger evidence and a further literature check focused on this interaction.

## Preliminary result

Identical sequences of downsampled and partly occluded sign crops were passed through Project 1. The study crossed 12 seeds, five mandatory sign classes, three occlusion severities, and five combinations of preferred and blocked turns. Each decision method received the same posterior mean. These were controlled image transformations and graph decision probes. They do not establish closed-loop field performance.

| Method | Incorrect committed turns | Legal advances out of 792 opportunities with a legal maneuver | Unnecessary holds |
|---|---:|---:|---:|
| Top-1 | 0/900 | 719 | 73 |
| Higher confidence threshold | 0/900 | 568 | 224 |
| Shared legal maneuver across hypotheses | 0/900 | 718 | 74 |

The prototype did not reduce illegal commitments because top-1 made none. It held once more than top-1 and chose a less preferred legal exit once. This is a negative result for the first data slice. [Machine-readable data](../evidence/city-rule-ablation.json).

For a paper-quality follow-up, collect **matched closed-loop pairs** from distinct junctions. Use the same actual sign, occlusion timing, camera frames before the intervention, and arrival budget. In one pair member leave a legal maneuver common to both hypotheses open. In the other, block it with a moving vehicle that stops at a preset visual distance. Repeat with target locations making the alternative either useful or irrelevant. Freeze thresholds before holding out sign artwork and geometry. Compare the same driver with top-1, calibrated confidence abstention, passive temporal fusion, and action-conditioned re-observation. Primary measures are invalid committed turns per opportunity and avoidable holds per safe available exit. Secondary measures include delay, meters spent creeping, missed destinations, route length and how often a second look changes the selected maneuver. Report paired differences and occlusion-versus-planning failure cases. If the action-conditioned policy fails to beat those baselines on held-out cases, the novelty claim should stay open.

```bash
cd leftdrive
/usr/bin/python3 scripts/city_rule_ablation.py --seeds 12 --output runs/city-rule-ablation.json
```
