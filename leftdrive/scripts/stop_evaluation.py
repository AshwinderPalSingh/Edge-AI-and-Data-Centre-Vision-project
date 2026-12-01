#!/usr/bin/env python3
"""Count stopped episodes away from required traffic stops and goal zones."""
import argparse
import json
from pathlib import Path

import numpy as np


def stop_episodes(rows):
    start=None
    moving=False
    for i,row in enumerate(rows):
        if row["speed"]>.45:
            moving=True
        stationary=moving and row["speed"]<.15
        if stationary and start is None:
            start=i
        if start is not None and (not stationary or i==len(rows)-1):
            end=i if not stationary else i+1
            path=rows[start:end]
            if len(path)>1 and path[-1]["stamp"]-path[0]["stamp"]>=.8:
                yield end,path
            start=None


def inspect(run):
    result=json.loads((run/"result.json").read_text())
    truth=json.loads((run/"truth.json").read_text())
    samples={}
    for line in (run/"trajectory.jsonl").open():
        row=json.loads(line)
        stamp=row["stamp"]
        if stamp not in samples or row["speed"]>samples[stamp]["speed"]:
            samples[stamp]=row
    track=[samples[t] for t in sorted(samples)]
    total=[]
    goal=np.array([truth["goal"]["x"],truth["goal"]["y"]])
    for end,path in stop_episodes(track):
        pose=path[-1]["pose"]
        gaps=[r["actual_gap"] for r in path if r["actual_gap"] is not None]
        if np.linalg.norm(np.array(pose[:2])-goal)<=truth["goal"]["radius"]:
            reason="goal"
        elif end==len(track) and result["controlled_stop"]:
            reason="reported blockage"
        elif gaps and np.median(gaps)<=3.0:
            reason="vehicle clearance"
        elif result["expected_sign_action"]=="stop" and abs(pose[0]+16.93)<1.4 and (
                abs(pose[1]+2.27-truth["line_y"])<1.2):
            reason="STOP approach"
        else:
            reason="unrequired by scene"
        total.append(dict(stamp=path[0]["stamp"],duration_s=path[-1]["stamp"]-path[0]["stamp"],
                          reason=reason,pose=pose[:2]))
    return dict(run=run.name,method=result["method"],stops=total,
                unrequired=sum(r["reason"]=="unrequired by scene" for r in total))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    scores=[inspect(f.parent) for f in sorted(args.root.glob("*/result.json"))]
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(scores,indent=2)+"\n")
