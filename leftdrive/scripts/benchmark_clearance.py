#!/usr/bin/env python3
"""Fit and score perception on paired Gazebo camera sweeps with held-out streets."""
import argparse
from dataclasses import replace
import gzip
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/leftdrive_ros"))

from leftdrive_ros.city_driver import CityDriver, bypass_conflicts, opposing_lane_preview
from leftdrive_ros.city_map import RoadMap
from leftdrive_ros.clearance import (BYPASS_SPEED, FEATURES, REGION_FEATURES, Clearance, Detectability,
                                    PassQuery, View, fit_logistic, projected_box, region_design,
                                    region_score, view_features)
from leftdrive_ros.geometry import Camera
from leftdrive_ros.vision import Vision, project_vehicles, work_zone_barriers


CAMERA = Camera()
ORIGIN = np.zeros(2)
DIRECTION = np.array([1., 0.])
LATERAL = -3.7
METHODS = ("legacy", "geometry", "single", "region_baseline", "temporal", "temporal_fixed_position")
COVERAGES = (.10, .20, .30, .40, .50, .60)
TARGET_COVERAGE = .30


def save(path, item):
    path.write_text(json.dumps(item, indent=2, allow_nan=False) + "\n")


def file_sha(path):
    digest=hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024*1024),b""):
            digest.update(block)
    return digest.hexdigest()


def read_rgb(path):
    image = cv2.imread(str(path))
    if image is None or image.shape[:2] != (CAMERA.height, CAMERA.width):
        raise ValueError(f"Missing or invalid RGB image {path}")
    return image


def exposure_label(image, empty, distance, pitch):
    """Use the scene-matched empty frame and a separate evaluator pose."""
    camera = replace(CAMERA, pitch=CAMERA.pitch + pitch)
    expected, _ = projected_box(camera, np.array([[distance, LATERAL]]))
    left, top, right, bottom = expected[0].astype(int)
    margin = max(12, int(.32 * (right-left)))
    a, b = max(0, left - margin), max(0, top - margin)
    c, d = min(camera.width, right + margin), min(camera.height, bottom + margin)
    changed = np.max(cv2.absdiff(image, empty), axis=2) > 16
    rows, cols = np.where(changed[b:d, a:c])
    outside = int(changed.sum()) - len(rows)
    if outside > 250:
        raise ValueError(f"Background mismatch outside target region at {distance} m: {outside} pixels")
    if len(rows) < 16:
        return len(rows), None
    return len(rows), [int(a+cols.min()), int(b+rows.min()), int(a+cols.max()+1), int(b+rows.max()+1)]


def associates(vehicle, target_box, distance):
    if target_box is None or vehicle.get("xy") is None or vehicle["confidence"] < .17:
        return False
    x1, y1, x2, y2 = vehicle["box"]
    a, b, c, d = target_box
    overlap = max(0., min(x2,c)-max(x1,a)) * max(0., min(y2,d)-max(y1,b))
    covered = overlap / ((c-a)*(d-b))
    projected = vehicle["xy"]
    return (covered >= .45 and abs(projected[1] - LATERAL) < 1.4 and
            abs(projected[0] - distance) < max(4., .13*distance))


def infer(vision, image):
    start = time.perf_counter()
    raw = vision.traffic.predict_crop(image,0,0,512)
    after_full = time.perf_counter()
    refined = vision.traffic.refine(image,raw)
    after_refined = time.perf_counter()
    markers, ridges = vision.roads(image)
    after_road = time.perf_counter()
    barriers = work_zone_barriers(image,CAMERA)
    times = 1e3*np.array([after_full-start, after_refined-start, after_road-after_refined])
    return dict(markers=markers, ridges=ridges,
                variants=[project_vehicles(raw,CAMERA)+barriers, project_vehicles(refined,CAMERA)+barriers],
                detection_ms=times.tolist())


def extract(capture, weights, cache, replication=False):
    scenes_path = capture / "scenes.json"
    scenes = json.loads(scenes_path.read_text())
    expected=(12,{"test"}) if replication else (16,{"fit", "calibrate", "test"})
    if (len(scenes),{s["split"] for s in scenes}) != expected:
        raise ValueError("A complete Gazebo capture matching the requested study split is required")
    if cache.exists():
        previous=json.loads(cache.read_text())
        if (previous["input"] != scenes_path.as_posix() or previous["weights_sha256"] != file_sha(weights)
                or previous["scene_manifest_sha256"] != file_sha(scenes_path)):
            raise ValueError("Cache belongs to a different capture or YOLO weights")
        return previous
    vision = Vision(ROOT.parent/"project1_classification",weights,city=True)
    cache_data = dict(input=scenes_path.as_posix(), scene_manifest_sha256=file_sha(scenes_path),
                      weights_sha256=file_sha(weights), scenes=[])
    for scene in scenes:
        folder = capture / scene["name"]
        empty = read_rgb(folder/"empty.png")
        frames = {}
        for distance in scene["ranges"]:
            image = read_rgb(folder/f"{distance}.png")
            pixels, label = exposure_label(image,empty,distance,scene["pitch_offset"])
            entry = infer(vision,image)
            entry.update(visible_pixels=pixels, target_box=label,
                         usable=[any(associates(v,label,distance) for v in variant) for variant in entry["variants"]])
            frames[str(distance)] = entry
        cache_data["scenes"].append(dict(scene, empty=infer(vision,empty), frames=frames))
        print(f"Inferred {scene['split']} {scene['name']}", flush=True)
    save(cache, cache_data)
    return cache_data


def load_release(path, replication):
    with gzip.open(path,"rt",encoding="utf-8") as source:
        data=json.load(source)
    expected=(12,{"test"}) if replication else (16,{"fit","calibrate","test"})
    scenes=data["scenes"]
    if (data["schema"]!=1 or (len(scenes),{s["split"] for s in scenes})!=expected or
            any(len(s["frames"])!=33 for s in scenes)):
        raise ValueError("The observation archive does not match the requested split")
    return data


def observation(row, crop, capture_time):
    return dict(stamp=capture_time, vehicles=row["variants"][crop],traffic_crop=bool(crop),
                markers=row["markers"],ridges=row["ridges"])


def fit(scenes):
    features, labels = [], []
    for scene in scenes:
        if scene["split"] != "fit":
            continue
        for distance, frame in scene["frames"].items():
            for crop in range(2):
                view = View.from_observation(observation(frame,crop,0.),ORIGIN,0.)
                point = np.array([[float(distance), LATERAL]])
                features.append(view_features(CAMERA,point,view)[0])
                labels.append(frame["usable"][crop])
    return Detectability.fit(np.asarray(features),np.asarray(labels)), len(labels)


def intersect_time(distance, speed, blocker):
    """First rectangle intersection on the frozen straight reference pass."""
    finish = blocker + 15.5
    stations = np.r_[np.arange(0.,finish,.05),finish]
    t = stations / BYPASS_SPEED
    merge = np.clip(stations / 10.,0.,1.)
    back = np.clip((stations-blocker-5.5)/10.,0.,1.)
    smooth = lambda value: value*value*(3.-2.*value)
    ego_y = LATERAL*(smooth(merge)-smooth(back))
    # Rear-axle origin for ego, upright vehicle centres on the opposing lane.
    hit = (np.abs(ego_y-LATERAL) < 1.9) & (np.abs(stations+1.45-distance+speed*t) < 4.3)
    return float(t[hit][0]) if np.any(hit) else None


def replay(scene, model, distance, speed, present, phase, delivery_delay, region_baseline):
    blocker = scene["blocker_x"]
    finish = blocker+15.5
    query = PassQuery(ORIGIN,DIRECTION,LATERAL,5.,finish-3.,finish,4.6,scene["edge_left"])
    assessor = Clearance(model)
    track_source = CityDriver(RoadMap({},{},{}),"",[])
    track_source.loc.xy = ORIGIN.copy()
    current = None
    first_exposed = first_track = prior_match = None
    history = [int(x) for x in scene["ranges"] if x >= distance]
    has_left_censor = scene["frames"][str(history[-1])]["visible_pixels"] >= 16
    for index, sample in enumerate(reversed(history)):
        captured=(distance-sample)/speed-delivery_delay
        crop=int((phase+index)%3==2)
        row = scene["frames"][str(sample)] if present else scene["empty"]
        current=observation(row,crop,captured)
        assessor.observe(current,ORIGIN,0.)
        track_source.traffic(current["vehicles"],captured)
        if present and row["visible_pixels"]>=16 and first_exposed is None:
            first_exposed=captured
        if present and row["usable"][crop]:
            if prior_match is not None and captured-prior_match<=1.0 and first_track is None:
                first_track=captured+delivery_delay
            prior_match=captured
    distances=np.linspace(5.,blocker+12.,16)
    paths=np.column_stack((distances,np.full(len(distances),LATERAL)))
    lead = next((track for track in track_source.tracks if abs(track.point[1])<1.85 and
                 abs(track.point[0]-blocker)<5.),None)
    occupied=bypass_conflicts(track_source.tracks,paths,distances/2.2,DIRECTION,lead)
    start=time.perf_counter()
    outcome=assessor.assess(query,0.,occupied)
    overhead_ms=1e3*(time.perf_counter()-start)
    fixed=assessor.assess(query,0.,occupied,propagate=False)
    preview=opposing_lane_preview(current,blocker)
    hit=intersect_time(distance-speed*delivery_delay,speed,blocker) if present else None
    deadline=None if hit is None else min(0.,hit-.65)
    rank_baseline=region_score(outcome,region_baseline,temporal=False) if region_baseline is not None else 0.
    scores=dict(legacy=float(preview),geometry=outcome["geometric"],single=outcome["single"],
                region_baseline=rank_baseline,
                temporal=outcome["score"] if outcome["temporal"]>0. else 0.,
                temporal_fixed_position=fixed["score"] if fixed["temporal"]>0. else 0.)
    return dict(scene=scene["name"],street="-".join(scene["edge"]),split=scene["split"],
                distance=distance,speed=speed,present=present,phase=phase,delay_s=delivery_delay,
                hazard=hit is not None,occupied=occupied,preview=preview,score=scores,
                ingress_unchecked=outcome["junction_ingress"], runtime_state=outcome["state"],
                evidence={key:outcome[key] for key in REGION_FEATURES + ("temporal",)},
                overhead_ms=overhead_ms, exposed_at=first_exposed, track_at=first_track,
                exposure_left_censored=bool(present and has_left_censor), deadline=deadline)


def all_cases(scenes, model, split, region_baseline=None):
    for scene in scenes:
        if scene["split"] != split:
            continue
        for distance in (18,24,30,38,46,54,62,70):
            for speed in (2.4,4.6):
                for phase in range(3):
                    for delay in (.08,.29,.52):
                        yield replay(scene,model,distance,speed,False,phase,delay,region_baseline)
                        yield replay(scene,model,distance,speed,True,phase,delay,region_baseline)


def ranking(rows, method, coverage):
    available = {}
    for row in rows:
        if not row["occupied"] and row["score"][method] > 0.:
            score = row["score"][method]
            count, hazards = available.get(score,(0,0))
            available[score] = (count+1,hazards+int(row["hazard"]))
    remaining=coverage*len(rows)
    observed=0.
    ranked=0.
    for count,hazards in (available[score] for score in sorted(available,reverse=True)):
        granted=min(remaining,count)
        observed+=granted*hazards/count
        ranked+=granted
        remaining-=granted
        if remaining<=1e-10:
            break
    return dict(coverage=ranked/len(rows),risk=observed/ranked if ranked else None,
                at_target=remaining<=1e-10)


def cluster_interval(rows, method, baseline, coverage):
    streets = sorted({row["street"] for row in rows})
    groups = [[row for row in rows if row["street"]==street] for street in streets]
    rng=np.random.default_rng(20261201)
    differences=[]
    for picks in rng.integers(len(groups),size=(300,len(groups))):
        replica=[row for pick in picks for row in groups[pick]]
        a,b=(ranking(replica,name,coverage) for name in (method,baseline))
        if a["at_target"] and b["at_target"]:
            differences.append(a["risk"]-b["risk"])
    return dict(percentile95=np.quantile(differences,[.025,.975]).tolist() if differences else None,
                comparable_resamples=len(differences),clusters=len(streets))


def cutoff(rows):
    eligible=sorted((row["score"]["temporal"] for row in rows if not row["occupied"] and
                     row["score"]["temporal"]>0.),reverse=True)
    desired=max(1,round(TARGET_COVERAGE*len(rows)))
    return eligible[min(len(eligible),desired)-1] if eligible else 1.


def summarize(rows):
    hazard=[r for r in rows if r["hazard"]]
    observed=[r for r in hazard if r["exposed_at"] is not None and not r["exposure_left_censored"]]
    delays=[r["track_at"]-r["exposed_at"] for r in observed if r["track_at"] is not None]
    naive=[r for r in rows if r["preview"] and not r["occupied"]]
    return dict(opportunities=len(rows), hazards=len(hazard),
                legacy_actual=dict(clear=len(naive),false_clear=sum(r["hazard"] for r in naive)),
                exposure=dict(uncensored_visible=len(observed), usable_within_recording=len(delays),
                              median_delay_s=float(np.median(delays)) if delays else None,
                              visible_left_censored=sum(r["exposure_left_censored"] for r in hazard),
                              late_or_missing=sum(r["track_at"] is None or r["track_at"]>r["deadline"] for r in hazard)),
                unchecked_ingress=sum(r["ingress_unchecked"] for r in rows),
                runtime_states={s:sum(r["runtime_state"]==s for r in rows) for s in ("clear","unknown","occupied")},
                method_curve={m:{str(c):ranking(rows,m,c) for c in COVERAGES} for m in METHODS},
                clearance_overhead_p95_ms=float(np.quantile([r["overhead_ms"] for r in rows],.95)))


def benchmark(args):
    args.output.mkdir(parents=True,exist_ok=True)
    capture=args.capture.resolve()
    weights=ROOT/"assets/yolov8n.pt"
    replication=args.frozen_model is not None
    dataset=(load_release(capture,replication) if capture.suffix==".gz" else
             extract(capture,weights,args.output/"inference.json",replication))
    scenes=dataset["scenes"]
    streets={split:sorted({"-".join(s["edge"]) for s in scenes if s["split"]==split})
             for split in ("fit","calibrate","test")}
    if args.frozen_model is not None:
        path=args.frozen_model
        spec=json.loads(path.read_text())
        previous={tuple(sorted(edge.split("-"))) for key in ("fit_streets","calibration_streets","test_streets")
                  for edge in spec[key]}
        if previous.intersection(tuple(sorted(edge.split("-"))) for edge in streets["test"]):
            raise ValueError("Replication must use streets absent from the initial study")
        if spec["weights_sha256"] != dataset["weights_sha256"]:
            raise ValueError("Replication requires the frozen detector weights")
        model=Detectability.load(path)
        region_baseline=np.asarray(spec["baseline_coefficients"])
        calibration=[]
    else:
        model,fit_rows=fit(scenes)
        training=[row for row in all_cases(scenes,model,"fit") if not row["occupied"]]
        truth=[row["hazard"] for row in training]
        region_baseline=fit_logistic(np.asarray([region_design(row["evidence"],False) for row in training]),truth)
        region=fit_logistic(np.asarray([region_design(row["evidence"]) for row in training]),truth)
        calibration=list(all_cases(scenes,Detectability(model.coefficients,region=region),"calibrate",region_baseline))
        model=Detectability(model.coefficients,cutoff(calibration),region)
        specification=dict(schema=1,features=list(FEATURES),coefficients=model.coefficients.tolist(),
                           threshold=model.threshold,fit_rows=fit_rows,region_fit_rows=len(training),
                           region_features=list(REGION_FEATURES+("temporal",)),region_coefficients=region.tolist(),
                           baseline_coefficients=region_baseline.tolist(),weights_sha256=dataset["weights_sha256"],
                           fit_streets=streets["fit"],calibration_streets=streets["calibrate"],test_streets=streets["test"])
        path=args.output/"model.json"
        save(path,specification)
    test=list(all_cases(scenes,model,"test",region_baseline))
    combined=calibration+test
    with (args.output/"decisions.jsonl").open("w") as log:
        for row in combined:
            log.write(json.dumps(row,allow_nan=False)+"\n")
    timings=[f["detection_ms"] for s in scenes if s["split"]=="test" for f in s["frames"].values()]
    results=dict(schema=1,scenes=len(scenes),scene_manifest_sha256=dataset["scene_manifest_sha256"],
                 model_sha256=file_sha(path),replication=args.frozen_model is not None,
                 test_streets=sorted({r["street"] for r in test}),
                 python=platform.python_version(),opencv=cv2.__version__,numpy=np.__version__,
                 primary_coverage=TARGET_COVERAGE,calibration=summarize(calibration) if calibration else None,
                 test=summarize(test),
                 paired_delta_at_primary={base:cluster_interval(test,"temporal",base,TARGET_COVERAGE)
                                          for base in METHODS if base!="temporal"},
                 fixed_delta_at_primary=cluster_interval(test,"temporal_fixed_position","region_baseline",
                                                         TARGET_COVERAGE),
                 detector_wall_p95_ms=dict(zip(("full","full_and_crop","road_features"),
                                               np.quantile(timings,.95,axis=0).tolist())))
    save(args.output/"results.json",results)
    print(json.dumps(results["test"],indent=2))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture",type=Path,help="Gazebo capture directory or released observations.json.gz")
    parser.add_argument("output",type=Path)
    parser.add_argument("--frozen-model",type=Path,help="score independent replication scenes without refitting")
    benchmark(parser.parse_args())
