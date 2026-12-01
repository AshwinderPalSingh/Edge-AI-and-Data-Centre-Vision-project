#!/usr/bin/env python3
"""Replay each method on identical timestamped observations and score against held-out labels."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src/leftdrive_ros"))
from leftdrive_ros.behavior import METHODS, RoadMemory, SignDecision
from leftdrive_ros.geometry import Camera

CAMERA=Camera()


def sign_box(sign, ego):
    _,_,x,y,yaw=sign
    forward=np.array([math.cos(ego[2]),math.sin(ego[2])])
    left=np.array([-forward[1],forward[0]])
    axle=np.array(ego[:2])-1.45*forward
    pixels=[]
    for side in (-.57,.57):
        horizontal=np.array([x+side*math.cos(yaw),y+side*math.sin(yaw)])-axle
        for z in (1.23,2.37):
            pixel=CAMERA.pixel([forward@horizontal,left@horizontal],height=z)
            if pixel is None:
                return None
            pixels.append(pixel)
    points=np.array(pixels)
    a,b=points.min(axis=0),points.max(axis=0)
    if (min(b-a)<13 or min(a)<0 or b[0]>=CAMERA.width or b[1]>=CAMERA.height):
        return None
    return [*a,*b]


def iou(a,b):
    x=max(0.,min(a[2],b[2])-max(a[0],b[0]))
    y=max(0.,min(a[3],b[3])-max(a[1],b[1]))
    ab=x*y
    area_a=(a[2]-a[0])*(a[3]-a[1])
    area_b=(b[2]-b[0])*(b[3]-b[1])
    return ab/(area_a+area_b-ab)


def match(box,truth):
    if not truth:
        return None
    value,key=max((iou(box,b),k) for k,b in truth.items())
    return key if value>=.36 else None


def camera_pose_samples(run):
    path=run/"trajectory.jsonl"
    rows={row["stamp"]:row["pose"] for row in map(json.loads,path.open())}
    times=np.asarray(sorted(rows))
    poses=np.asarray([rows[t] for t in times])
    if len(poses):
        poses[:,2]=np.unwrap(poses[:,2])
    return times,poses


def match_manual_review(run, all_reviews):
    review=all_reviews.get(run.name)
    rgb=run/"rgb.mp4"
    if review is None or not rgb.is_file():
        return None
    digest=hashlib.sha256()
    with rgb.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576),b""):
            digest.update(chunk)
    return review if digest.hexdigest()==review["rgb_sha256"] else None


def replay(run, config, classes, role_labels, reviews):
    manifest=json.loads((run/"truth.json").read_text())
    declared=role_labels[manifest["scenario"]]
    if {name:class_id for name,class_id,*_ in manifest["signs"]} != declared:
        raise ValueError(f"Recorded scene and applicability labels differ in {run}.")
    methods={m:SignDecision(m,config,classes) for m in METHODS}
    assigned={}
    times,poses=camera_pose_samples(run)
    review=match_manual_review(run,reviews)
    destinations={"14":"stop","12":"priority"}
    expected=destinations[declared["applicable"]]
    memory=RoadMemory()
    previous=0.
    command=(0.,0.)
    counts={name:dict(visible=0,proposed=0,correct_crop_label=0,ever_proposed=False)
            for name in declared}
    windows=0
    for row in map(json.loads,(run/"frames.jsonl").open()):
        data,status,truth=row["data"],row["status"],row["truth"]
        if status["route"]!="entry":
            break
        if "ego" not in truth:
            continue
        now=data["stamp"]
        dt=min(.4,max(0.,now-previous)) if previous else .083
        previous=now
        memory.observe(data["markers"],now,dt,command)
        command=status["command"]
        gate=memory.decision_landmark(config["decision_marker"])
        entry=memory.path(config["entry"])
        if gate is None or not 3.5<gate[0]<config["decision_window"]:
            continue
        boxes={}
        if len(times) and times[0]<=now<=times[-1]:
            ego=[np.interp(now,times,column) for column in poses.T]
        else:
            ego=truth["ego"]
        for spec in manifest["signs"]:
            box=sign_box(spec,ego)
            if box is not None:
                boxes[spec[0]]=box
        if review is not None and row["video_frame"]==review["video_frame"]:
            boxes=review["boxes"]
        if "applicable" in boxes:
            windows+=1
        for key,box in boxes.items():
            counts[key]["visible"]+=1
            score=max(((iou(box,d["box"]),-i,d) for i,d in enumerate(data["signs"])),
                      default=(0,0,None))
            if score[0]>=.36:
                counts[key]["proposed"]+=1
                counts[key]["ever_proposed"]=True
                counts[key]["correct_crop_label"]+=int(score[2]["label"]==declared[key])
        for method,state in methods.items():
            choice=state.update(data["signs"],now,entry,gate)
            if choice is not None and method not in assigned:
                assigned[method]=match(choice["box"],boxes)
    results={}
    for name,method in methods.items():
        choice=method.choice
        action=None if choice is None else choice["action"]
        opportunity=int(windows>0)
        results[name]=dict(committed=choice,assigned_approach=assigned.get(name),
                           wrong_action=int(action is not None and action!=expected),
                           missed_applicable=int(opportunity and (
                               action!=expected or assigned.get(name)!="applicable")),
                           wrong_association=int(action is not None and assigned.get(name)=="other_approach"))
    return dict(scenario=manifest["scenario"],seed=manifest["seed"],
                decision_opportunities=int(windows>0),applicable_visible_frames=windows,
                crop_metrics=counts,expected_action=expected,methods=results)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs",nargs="+",type=Path)
    p.add_argument("--output",required=True,type=Path)
    args=p.parse_args()
    classes=json.loads((ROOT.parent/"project1_classification/outputs/classes.json").read_text())
    config=json.loads((ROOT/"src/leftdrive_ros/config/mission.json").read_text())
    labels=json.loads((ROOT/"evaluation/applicability.json").read_text())
    reviews=json.loads((ROOT/"evaluation/review_labels.json").read_text())
    results=[replay(run,config,classes,labels,reviews) for run in args.runs]
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(results,indent=2)+"\n")

if __name__=="__main__":
    main()
