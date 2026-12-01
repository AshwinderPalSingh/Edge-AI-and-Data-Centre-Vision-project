#!/usr/bin/env python3
"""Same checkpoint crops for top-1, confidence abstention, and maneuver agreement."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src/leftdrive_ros"))
from leftdrive_ros.city_scenario import regulatory_face
from leftdrive_ros.sign_rules import TURN_ALLOWED, permitted_turns
from leftdrive_ros.vision import ProjectOne


def track_images(face, rng, severity):
    alpha=face[:,:,3,None]/255
    base=((1-alpha)*rng.uniform(45,170)+(alpha*face[:,:,:3])).astype(np.uint8)
    x_side=rng.choice((1,-1))
    skew=rng.uniform(-15,15)
    y_cut=rng.uniform(45,121)
    fraction=rng.uniform(.12,.39)*severity
    for index,side in enumerate((37,44,55,67,84)):
        lx=256*fraction*(1-.12*index)
        img=base.copy()
        if severity:
            x1,x2=(0,int(lx)) if x_side<0 else (256-int(lx),256)
            cv2.rectangle(img,(x1,int(y_cut)),(x2,256),(91,83,78),-1)
        src=np.float32([[0,0],[255,0],[255,255],[0,255]])
        warp=cv2.getPerspectiveTransform(src,np.float32([[max(skew,0),0],[255,8],
                                                        [254-abs(skew),255],[max(-skew,0),245]]))
        img=cv2.warpPerspective(img,warp,(256,256),borderMode=cv2.BORDER_REPLICATE)
        down=cv2.resize(img,(side,side),interpolation=cv2.INTER_AREA)
        noise=rng.normal(0,1.2+1.3*severity,down.shape)
        yield np.clip(down.astype(float)*rng.uniform(.8,1.11)+noise,0,255).astype(np.uint8)


def benchmark(output, seeds):
    cv2.setNumThreads(2)
    project=ProjectOne(ROOT.parent/"project1_classification")
    classes=project.meta["classes"]
    modes=("top1","abstain","consensus")
    scenarios=[
        (("right","straight","left"),set()),
        (("left","straight","right"),set()),
        (("right","left","straight"),{"straight"}),
        (("straight","right","left"),{"left"}),
        (("straight","left","right"),{"right"}),
    ]
    counts={mode:defaultdict(int) for mode in modes}
    paired=defaultdict(int)
    details=[]
    for seed in range(seeds):
        for label in TURN_ALLOWED:
            for severity in (0,1,2):
                rng=np.random.default_rng(np.random.SeedSequence([seed,int(label),severity]))
                face=regulatory_face(label)
                probs=np.mean([project.classify(im)[2] for im in track_images(face,rng,severity)],axis=0)
                permitted={mode:permitted_turns(classes,probs,mode) for mode in modes}
                for order,blocked in scenarios:
                    feasible=TURN_ALLOWED[label]-blocked
                    taken={}
                    for mode,allowed in permitted.items():
                        move=next((choice for choice in order if choice in allowed-blocked),None)
                        taken[mode]=move
                        totals=counts[mode]
                        totals["opportunities"]+=1
                        totals["legal_possible"]+=bool(feasible)
                        totals["wrong_turns"]+=move is not None and move not in feasible
                        totals["legal_progress"]+=move in feasible
                        totals["abstentions"]+=move is None
                        totals["unnecessary_holds"]+=move is None and bool(feasible)
                        if move in feasible:
                            totals["extra_route_rank"]+=order.index(move)-min(order.index(x) for x in feasible)
                    first=taken["top1"] is not None and taken["top1"] not in feasible
                    improved=taken["consensus"] is not None and taken["consensus"] not in feasible
                    paired["fixed_top1_errors"]+=bool(first and not improved)
                    paired["new_errors"]+=bool(improved and not first)
                    details.append(dict(seed=seed,truth=label,severity=severity,blocked=sorted(blocked),
                                        preference=order,primary=classes[int(probs.argmax())],
                                        probability=float(probs.max()),choices=taken))
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(dict(summary=counts,paired=paired,details=details),indent=2)+"\n")
    print(json.dumps(counts))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds",type=int,default=10)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    benchmark(args.output,args.seeds)
