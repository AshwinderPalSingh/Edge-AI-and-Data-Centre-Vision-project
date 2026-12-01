#!/usr/bin/env python3
"""Run the held-out matrix with a shared source fingerprint and isolated simulator domains."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from queue import Queue

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src/leftdrive_ros"))
from leftdrive_ros.behavior import METHODS


def fingerprint():
    digest=hashlib.sha256()
    patterns=("src/**/*.py","src/**/*.cpp","src/**/*.xml","src/**/*.txt","src/**/*.json",
              "evaluation/heldout.json","evaluation/applicability.json","requirements.txt")
    for path in sorted(set(p for glob in patterns for p in ROOT.glob(glob))):
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def run(root, task, slot, timeout):
    scenario,seed,method=task
    run=root/f"{scenario}-{seed}-{method}"
    if (run/"result.json").is_file():
        return task,"existing"
    run.mkdir(parents=True,exist_ok=True)
    env=os.environ.copy()
    env.update(ROS_DOMAIN_ID=str(70+slot),LEFTDRIVE_MASTER=f"http://127.0.0.1:{11480+slot}")
    with (run/"launch.log").open("w") as log:
        exe=[str(ROOT/"scripts/run.sh"),f"scenario:={scenario}",f"seed:={seed}",
             f"method:={method}",f"output:={run}",f"timeout:={timeout:.1f}",
             f"record:={'true' if method=='geometry' else 'false'}"]
        subprocess.run(exe,cwd=ROOT,env=env,check=True,stdout=log,stderr=subprocess.STDOUT)
    if not (run/"result.json").is_file():
        raise RuntimeError(f"No evaluator result for {run}. See {run/'launch.log'}.")
    return task,json.loads((run/"result.json").read_text())["reported"]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=ROOT/"runs/current-study")
    p.add_argument("--jobs",type=int,default=1)
    p.add_argument("--timeout",type=float,default=125.)
    p.add_argument("--matrix",type=Path,default=ROOT/"evaluation/heldout.json")
    args=p.parse_args()
    if not 1<=args.jobs<=5:
        p.error("--jobs must be 1 to 5.")
    root=args.output.resolve()
    root.mkdir(parents=True,exist_ok=True)
    plan=json.loads(args.matrix.read_text())
    locked=root/"frozen.json"
    freeze={"source_sha256":fingerprint(),"matrix":plan,"methods":METHODS,
            "per_run_wall_timeout_s":args.timeout}
    freeze=json.loads(json.dumps(freeze))
    if locked.exists() and json.loads(locked.read_text())!=freeze:
        p.error("The frozen matrix or source fingerprint changed. Use a new output directory.")
    locked.write_text(json.dumps(freeze,indent=2)+"\n")
    slots=Queue()
    for i in range(args.jobs):
        slots.put(i)
    def with_slot(task):
        slot=slots.get()
        try:
            return run(root,task,slot,args.timeout)
        finally:
            slots.put(slot)
    tasks=[(case["scenario"],case["seed"],method) for case in plan
           for method in ("geometry","single","temporal")]
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for task,status in pool.map(with_slot,tasks):
            print(*task,status,flush=True)


if __name__=="__main__":
    main()
