#!/usr/bin/env python3
"""Compare the official checkpoints on the same Gazebo frames."""
import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src/leftdrive_ros"))
from leftdrive_ros.vision import Panoptic,Yolo

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("images",nargs="+",type=Path)
    p.add_argument("--rounds",type=int,default=4)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    root=Path(__file__).resolve().parents[1]
    cv2.setNumThreads(2)
    frames={path.name:cv2.imread(str(path)) for path in args.images}
    if any(frame is None for frame in frames.values()):
        p.error("All images must decode.")
    out={}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    for name, Model, fn in (("yolov8n",Yolo,"detect"),("yolopv2",Panoptic,"predict")):
        model=Model(root/"assets"/f"{name}.pt")
        run=getattr(model,fn)
        for _ in range(3):
            run(next(iter(frames.values())))
        details={}
        for frame_name,frame in frames.items():
            sample=[]
            for _ in range(args.rounds):
                started=time.perf_counter()
                prediction=run(frame)
                sample.append(1000*(time.perf_counter()-started))
            road_fraction=lane_fraction=None
            annotated=frame.copy()
            if name=="yolopv2":
                prediction,road,lane=prediction
                road_fraction=float((road>0).mean())
                lane_fraction=float(lane.mean())
                overlay=annotated.copy()
                overlay[road>0]=(25,200,45)
                overlay[lane>0]=(40,90,245)
                annotated=cv2.addWeighted(annotated,.65,overlay,.35,0)
            for detection in prediction:
                x,y,r,b=map(int,detection["box"])
                cv2.rectangle(annotated,(x,y),(255 if r<0 else r,b),(235,90,40),2)
            cv2.imwrite(str(args.output.parent/f"{name}_{frame_name}"),annotated)
            details[frame_name]=dict(p50_ms=float(np.median(sample)),
                                     p95_ms=float(np.percentile(sample,95)),detections=prediction,
                                     road_fraction=road_fraction,lane_fraction=lane_fraction)
        out[name]=details
        args.output.write_text(json.dumps(out,indent=2)+"\n")
        print(name,[(f,round(x["p50_ms"],1)) for f,x in details.items()],flush=True)
if __name__=="__main__":
    main()
