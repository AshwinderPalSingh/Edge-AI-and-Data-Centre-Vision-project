#!/usr/bin/env python3
"""Align camera-based bumper estimates with independently logged truth gaps."""
import argparse
import bisect
import json
from pathlib import Path

import numpy as np


def scores(errors):
    return dict(pairs=len(errors),
                bias_m=float(np.mean(errors)) if len(errors) else None,
                mae_m=float(np.mean(np.abs(errors))) if len(errors) else None,
                p95_absolute_error_m=float(np.percentile(np.abs(errors),95)) if len(errors) else None)


def compare(run):
    samples={}
    for line in (run/"trajectory.jsonl").open():
        row=json.loads(line)
        samples[row["stamp"]]=row["actual_gap"]
    times=sorted(samples)
    ranges={"under_5m":[],"5_to_12m":[],"12_to_20m":[],"above_20m":[]}
    estimates=0
    pairs=[]
    for line in (run/"frames.jsonl").open():
        status=json.loads(line)["status"]
        gap=status["gap"]
        if gap is None:
            continue
        estimates+=1
        stamp=status["stamp"]
        i=bisect.bisect_left(times,stamp)
        if not 0<i<len(times):
            continue
        a,b=times[i-1:i+1]
        lo,hi=samples[a],samples[b]
        if lo is None or hi is None or b-a>.30:
            continue
        truth=lo+(hi-lo)*(stamp-a)/(b-a)
        error=gap-truth
        band=("under_5m" if truth<5 else "5_to_12m" if truth<12 else
              "12_to_20m" if truth<20 else "above_20m")
        pairs.append(error)
        ranges[band].append(error)
    return dict(run=run.name,eligible_estimates=estimates,**scores(pairs),
                distance_bands={band:scores(group) for band,group in ranges.items()})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs",nargs="+",type=Path)
    parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps([compare(path) for path in args.runs],indent=2)+"\n")
