#!/usr/bin/env python3
"""Summarize closed-loop and fixed-frame paired sign experiments."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

METHODS=("single","temporal","geometry")


def signed_delta(paired,a,b,metric):
    sample=np.array([r[a][metric]-r[b][metric] for r in paired if a in r and b in r],float)
    if not len(sample):
        return None
    rng=np.random.default_rng(87)
    boot=sample[rng.integers(0,len(sample),(10000,len(sample)))].mean(axis=1)
    return dict(pairs=len(sample),change_percentage_points=100*float(sample.mean()),
                percentile_interval_pp=(100*np.percentile(boot,[2.5,97.5])).tolist(),
                better=int((sample<0).sum()),worse=int((sample>0).sum()),tied=int((sample==0).sum()))


def median_if(values):
    return float(np.median(values)) if values else None


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_root",type=Path)
    p.add_argument("replay",type=Path)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    closed=[json.loads(path.read_text()) for path in sorted(args.run_root.glob("*/result.json"))]
    if not closed:
        p.error("No closed-loop runs found.")
    replays=json.loads(args.replay.read_text())
    paired=defaultdict(dict)
    for row in closed:
        paired[row["scenario"],row["seed"]][row["method"]]=row
    closed_summary={}
    for method in METHODS:
        group=[r for r in closed if r["method"]==method]
        totals={key:sum(int(r[key]) for r in group) for key in (
            "goal","controlled_stop","decision_opportunities","wrong_sign_action","missed_applicable",
            "sign_execution_error","unnecessary_stop","collisions","departure_events","detour_success")}
        totals.update(runs=len(group),detour_trials=sum(r["scenario"]=="detour" for r in group),
                      approaches_with_gap=sum(r["min_gap_m"] is not None for r in group),
                      seconds_below_following_gap=sum(r["seconds_below_following_gap"] for r in group))
        for key in ("min_gap_m","range_mae_m"):
            values=[r[key] for r in group if r[key] is not None]
            totals[f"median_run_{key}"]=median_if(values)
        totals["camera_command_sim_ms_median_run_p95"]=median_if(
            [r["camera_command_sim_ms"]["p95"] for r in group
             if r["camera_command_sim_ms"]["p95"] is not None])
        closed_summary[method]=totals
    open_summary={}
    open_pairs=[r["methods"] for r in replays if r["decision_opportunities"]]
    for method in METHODS:
        open_summary[method]={key:sum(r[method][key] for r in open_pairs)
                              for key in ("wrong_action","missed_applicable","wrong_association")}
    crops={}
    for role in ("applicable","other_approach"):
        relevant=[r["crop_metrics"][role] for r in replays if role in r["crop_metrics"]]
        crops[role]={key:sum(r[key] for r in relevant)
                     for key in ("visible","proposed","correct_crop_label","ever_proposed")}
        crops[role]["scenes"]=len(relevant)
    result=dict(closed_loop=closed_summary,closed_details=closed,
                replay=open_summary,replay_opportunities=len(open_pairs),crop_metrics=crops,
                paired_closed={f"geometry_vs_{m}":signed_delta(paired.values(),"geometry",m,"wrong_sign_action")
                               for m in ("single","temporal")},
                paired_replay={f"geometry_vs_{m}":signed_delta(open_pairs,"geometry",m,"wrong_action")
                               for m in ("single","temporal")})
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
