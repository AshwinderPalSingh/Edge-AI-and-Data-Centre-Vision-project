#!/usr/bin/env python3
"""Align two driver videos on the junction landmark range before the decision."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def episode(path):
    rows=[json.loads(row) for row in (path/"frames.jsonl").open()]
    rows=[r for r in rows if r["video_frame"] is not None]
    candidates=[r for r in rows if r["status"]["gate"] is not None and
                r["status"]["gate"]<=12.8 and r["status"]["route"]=="entry"]
    anchor=(candidates[0] if candidates else rows[0])["status"]["stamp"]
    times=np.array([r["status"]["stamp"]-anchor for r in rows])
    return cv2.VideoCapture(str(path/"driver.mp4")),times,rows


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("left",type=Path)
    p.add_argument("right",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--labels",nargs=2,required=True)
    args=p.parse_args()
    cv2.setNumThreads(2)
    runs=[episode(path) for path in (args.left,args.right)]
    args.output.parent.mkdir(parents=True,exist_ok=True)
    video=cv2.VideoWriter(str(args.output),cv2.VideoWriter_fourcc(*"mp4v"),12,(1920,582))
    if not video.isOpened():
        raise RuntimeError("Unable to open side-by-side video.")
    previous=[-1,-1]
    last=[None,None]
    for t in np.arange(-4.,14.,1/12):
        panels=[]
        for i,(capture,times,rows) in enumerate(runs):
            j=np.abs(times-t).argmin()
            frame=rows[j]["video_frame"]
            if frame!=previous[i]:
                if frame!=previous[i]+1:
                    capture.set(cv2.CAP_PROP_POS_FRAMES,frame)
                ok,image=capture.read()
                if not ok:
                    raise RuntimeError(f"Cannot read frame {frame} in panel {i}.")
                previous[i],last[i]=frame,image
            banner=np.full((42,960,3),(31,27,22),np.uint8)
            cv2.putText(banner,args.labels[i],(14,29),cv2.FONT_HERSHEY_SIMPLEX,.79,
                        (240,239,237),2,cv2.LINE_AA)
            panels.append(np.vstack((banner,last[i])))
        video.write(np.hstack(panels))
    video.release()
    for capture,_,_ in runs:
        capture.release()
