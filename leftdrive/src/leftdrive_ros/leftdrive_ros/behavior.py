"""Camera-only sign decisions and left-lane control."""
from collections import deque
from dataclasses import dataclass, field
import math

import numpy as np

from .geometry import extended, nearest, point_at

METHODS = ("single", "temporal", "geometry")
WHEELBASE = 2.86
FRONT = 3.72


def rotation(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c,-s],[s,c]])


def prior_step(speed, wanted, dt):
    return float(speed + np.clip(wanted-speed,-2.5*dt,1.65*dt))


class RoadMemory:
    """Maintain a local corridor from perceived marks, with bounded command fallback."""
    def __init__(self):
        self.last = {}
        self.points = {}
        self.speed = 0.
        self.steer = 0.
        self.fit_error = None

    def observe(self, observations, stamp, dt, command):
        current = {i:np.array(p) for i,p,_ in observations}
        self.speed = prior_step(self.speed, command[0], dt)
        self.steer = float(self.steer + np.clip(command[1]-self.steer,-1.6*dt,1.6*dt))
        yaw = self.speed*math.tan(self.steer)*dt/WHEELBASE
        transform = rotation(-yaw)
        translation = -transform @ np.array([self.speed*dt,0.])
        keys = [i for i in self.last.keys() & current.keys() if self.last[i][0]<17.]
        self.fit_error = None
        if len(keys)>=2 and dt > 0:
            a,b = (np.array([m[i] for i in keys]) for m in (self.last,current))
            centered_a, centered_b = a-a.mean(axis=0), b-b.mean(axis=0)
            cross = np.sum(centered_a[:,0]*centered_b[:,1]-centered_a[:,1]*centered_b[:,0])
            dot = np.sum(centered_a*centered_b)
            angle = math.atan2(cross,dot)
            matrix = rotation(angle)
            offset = np.median(b-a@matrix.T,axis=0)
            error = float(np.median(np.linalg.norm(b-a@matrix.T-offset,axis=1)))
            if abs(angle+yaw)<.14 and np.linalg.norm(offset-translation) < .44 and error<.20:
                transform,translation = matrix,offset
                self.fit_error = error
        for i,(point,seen) in list(self.points.items()):
            updated = transform@point+translation
            if stamp-seen>6.4 or updated[0]<-8. or np.linalg.norm(updated)>34:
                del self.points[i]
            else:
                self.points[i] = updated,seen
        # Blend briefly to limit pixel quantization without hiding newly seen curvature.
        for i,point in current.items():
            if i in self.points:
                previous,_ = self.points[i]
                if np.linalg.norm(previous-point)<.7:
                    point = point*.72+previous*.28
            self.points[i] = point,stamp
        self.last=current

    def path(self, *bounds):
        keys = [i for i in sorted(self.points) if any(a<=i<=b for a,b in bounds)]
        if len(keys) < 2:
            return None
        return np.array([self.points[i][0] for i in keys])

    def decision_landmark(self, i):
        known=self.landmark(i)
        if known is not None:
            return known
        recent=sorted(j for j in self.points if i-6<=j<i)
        if len(recent)<2 or recent[-1]<i-4:
            return None
        a,b=recent[-2:]
        first,second=self.landmark(a),self.landmark(b)
        step=(second-first)/(b-a)
        if not 1.35<np.linalg.norm(step)<2.3:
            return None
        return second+(i-b)*step

    def downstream_gate(self, first_marker):
        """Reacquire the near gate from the first visible straight-exit paint marks."""
        keys=sorted(j for j in self.last if first_marker<=j<=first_marker+4)
        if len(keys)<2:
            return None
        a,b=keys[0],keys[-1]
        first,second=self.last[a],self.last[b]
        step=(second-first)/(b-a)
        if not 1.25<np.linalg.norm(step)<2.45 or step[0]<1.1:
            return None
        gate=first-(a-first_marker+1)*step
        if not -1.0<gate[0]<10.5 or abs(gate[1])>2.4:
            return None
        return gate

    def landmark(self, i):
        entry = self.points.get(i)
        return None if entry is None else entry[0]


def boundary_adjustment(points, ridges):
    """Measure painted left-edge support against fiducial-backed local geometry."""
    if points is None or not ridges:
        return 0., 0
    a = points[:-1]
    d = np.diff(points,axis=0)
    length = np.linalg.norm(d,axis=1).clip(.01)
    samples = np.array(ridges)
    v = samples[:,None,:]-a
    arc = np.sum(v*d,axis=2)/length
    left = (d[:,0]*v[:,:,1]-d[:,1]*v[:,:,0])/length
    valid = (arc>=0)&(arc<=length)&(left>1.06)&(left<1.69)
    estimates = left[valid]-1.37
    if len(estimates)<4:
        return 0.,len(estimates)
    return float(np.clip(np.median(estimates),-.18,.18)),len(estimates)


@dataclass
class SignTrack:
    number: int
    stamp: float
    box: list
    xy: list
    method: str
    observations: deque = field(default_factory=lambda: deque(maxlen=9))
    spatial: deque = field(default_factory=lambda: deque(maxlen=9))

    def update(self, sign, stamp, relevance, offset):
        self.stamp = stamp
        self.box = sign["box"]
        self.xy = sign["xy"]
        self.method = sign["range_method"]
        self.observations.append(sign["probs"])
        self.spatial.append((relevance,offset))


class SignDecision:
    def __init__(self, method, config, classes):
        self.method = method
        self.config = config
        self.classes = classes
        self.tracks = {}
        self.serial = 0
        self.choice = None
        self.last_evidence = []
        self.conflict = False

    def update(self, signs, stamp, entry, gate):
        if self.choice is not None or gate is None or gate[0]>self.config["decision_window"]:
            return self.choice
        self.tracks = {i:t for i,t in self.tracks.items() if stamp-t.stamp<.75}
        self.conflict = False
        self.last_evidence = []
        path = extended(entry, 18., 6.) if entry is not None else None
        available = set(self.tracks)
        for sign in sorted(signs,key=lambda s:s["box"][0]):
            box = sign["box"]
            center = (np.array(box[:2])+box[2:])/2
            xy = np.array(sign["xy"])
            relevance,offset = 0.,None
            if path is not None:
                _, _, offset = nearest(path,xy)
                distance_score = math.exp(-.5*((offset-2.03)/.62)**2)
                along = gate[0]-xy[0]
                range_score = 1. if -1.4<=along<=7.5 else .22
                relevance = distance_score*range_score*(1. if sign["range_method"]=="post" else .91)
            scores = []
            for i in available:
                t = self.tracks[i]
                c = (np.array(t.box[:2])+t.box[2:])/2
                denominator = max(16.,.65*(box[2]-box[0])+45*(stamp-t.stamp))
                scores.append((float(np.linalg.norm(c-center))/denominator,i))
            eligible = [p for p in scores if p[0]<1.]
            if eligible:
                i = min(eligible)[1]
                available.remove(i)
            else:
                i = self.serial
                self.serial += 1
                self.tracks[i] = SignTrack(i,stamp,box,sign["xy"],sign["range_method"])
            self.tracks[i].update(sign,stamp,relevance,offset)
        usable = []
        for t in self.tracks.values():
            if t.stamp != stamp:
                continue
            probabilities = (t.observations[-1] if self.method=="single"
                             else np.mean(t.observations,axis=0))
            i = int(np.argmax(probabilities))
            label = self.classes[i]
            probability = float(probabilities[i])
            residuals = [o for _,o in t.spatial if o is not None]
            score = float(np.mean([r for r,_ in t.spatial]))
            if len(residuals)>2:
                score *= math.exp(-.5*(np.std(residuals)/.63)**2)
            on_left = (t.box[0]+t.box[2])/2<960*self.config["side_rule"]
            relevant = score>=self.config["sign_relevance"] if self.method=="geometry" else on_left
            record = dict(track=t.number, label=label, probability=probability,
                          relevance=score, offset=t.spatial[-1][1], box=t.box, xy=t.xy,
                          source=t.method, frames=len(t.observations), relevant=bool(relevant))
            self.last_evidence.append(record)
            count = 1 if self.method=="single" else 3
            if (relevant and label in self.config["sign_actions"]
                    and probability>=self.config["sign_probability"]
                    and len(t.observations)>=count):
                rank = probability*(score if self.method=="geometry" else 1.)
                usable.append((rank,record))
        if not usable or gate[0]>12.8:
            return None
        usable.sort(key=lambda item:item[0],reverse=True)
        rank,best = usable[0]
        if (len(usable)>1 and usable[1][1]["label"]!=best["label"]
                and rank-usable[1][0]<.075):
            self.conflict = True
            return None
        self.choice = {**best, "action":self.config["sign_actions"][best["label"]],
                       "stamp":stamp, "gate":float(gate[0])}
        return self.choice


def corridor_vehicle(vehicles, corridor, lower=4.7, upper=28., width=1.45, after=4.):
    if corridor is None:
        return None
    path = extended(corridor, 14., after)
    candidates = []
    for vehicle in vehicles:
        if vehicle["xy"] is None:
            continue
        x,y = vehicle["xy"]
        if lower < x < upper and nearest(path,np.array([x,y]))[0]<width:
            candidates.append(vehicle)
    return min(candidates,key=lambda v:v["xy"][0],default=None)


class Driver:
    def __init__(self, method, config, classes):
        self.config = config
        self.sign = SignDecision(method,config,classes)
        self.memory = RoadMemory()
        self.route = "entry"
        self.command = (0.,0.)
        self.stamp = None
        self.stop_since = None
        self.stop_done = False
        self.terminal = None
        self.obstacle_history = deque(maxlen=36)
        self.west_seen = -math.inf
        self.last_gap = None
        self.stopped_for_hazard_at = None
        self.desired_gap = config["standstill_gap"]

    def update(self, data):
        now = data["stamp"]
        dt = .083 if self.stamp is None else min(max(now-self.stamp,0.),.4)
        self.stamp = now
        c = self.config
        self.memory.observe(data["markers"],now,dt,self.command)
        entry = self.memory.path(c["entry"])
        gate = (self.memory.decision_landmark(c["decision_marker"]) if self.route=="entry"
                else self.memory.landmark(c["decision_marker"]))
        downstream_gate = (self.memory.downstream_gate(c["direct"][0])
                           if self.route=="entry" else None)
        if downstream_gate is not None:
            gate = downstream_gate
        direct = self.memory.path(c["entry"],c["direct"],c["arrival"])
        west = self.memory.path(c["entry"],c["diversion"],c["arrival"])
        choice = self.sign.choice
        ahead = gate is not None and gate[0]>-2.
        if self.route=="entry":
            choice = self.sign.update(data["signs"],now,entry,gate)
        active = direct if self.route=="direct" else west if self.route=="diversion" else entry
        entry_exit=(c["direct"][0],c["direct"][0]+4)
        if self.route=="entry" and downstream_gate is not None:
            active=self.memory.path(c["entry"],entry_exit)
        distance = None
        reason = "left-lane cruise"
        speed = c["cruise_speed"]
        front = corridor_vehicle(data["vehicles"],direct if self.route=="entry" else active,
                                 after=21. if self.route=="entry" else 4.)
        if (self.route=="entry" and ahead and gate[0]<26. and front is not None
                and front["xy"][0]-gate[0]>3.6):
            self.obstacle_history.append((now,front["xy"][0]-gate[0]))
        while self.obstacle_history and now-self.obstacle_history[0][0]>4.:
            self.obstacle_history.popleft()
        persistent = (len(self.obstacle_history)>=5
                      and self.obstacle_history[-1][0]-self.obstacle_history[0][0]>.65
                      and now-self.obstacle_history[-1][0]<2.6
                      and np.std([v for _,v in self.obstacle_history])<2.0)
        if persistent:
            times,ranges=np.asarray(self.obstacle_history).T
            slope=np.polyfit(times-times[0],ranges,1)[0]
            persistent=abs(slope)<.85
        seen_west = False
        if self.route=="entry" and ahead:
            few = [p for i,(p,t) in self.memory.points.items()
                   if 73<=i<=85 and now-t<2.9 and p[1]>1.35]
            seen_west = bool(few)
            branch_vehicles = [v for v in data["vehicles"] if v["xy"] is not None
                               and 2.1 < v["xy"][1]-gate[1] < 13
                               and -.35 < v["xy"][0]-gate[0] < 10.5]
            turn = self.memory.path((72,85))
            west_vehicle = corridor_vehicle(branch_vehicles,turn,width=2.15,after=8.)
            # At a shallow viewing angle the turn may end before the observed car.
            # A vehicle alongside visible exit marks is enough to defer the turn.
            near_exit = (seen_west and any(
                v["confidence"]>=.38 and
                min(abs(v["xy"][0]-mark[0]) for mark in few)<2.6 and
                v["xy"][1]>=max(2.5,min(mark[1] for mark in few)-.45)
                for v in branch_vehicles))
            if west_vehicle is not None or near_exit:
                self.west_seen = now
        west_blocked = now-self.west_seen < 2.8
        if self.route=="entry" and ahead and gate[0]<14.:
            speed = min(speed,c["junction_speed"])
            reason = "junction approach"
            if self.sign.conflict:
                speed = min(speed,.8)
                reason = "conflicting sign observations"
            if choice and choice["action"]=="stop" and not self.stop_done:
                # The line is approximately half a metre beyond the landmark.
                remaining = gate[0]-c["stop_gate_clearance"]
                allowed = math.sqrt(2*1.2*max(0.,remaining-.18))
                speed = min(speed,allowed)
                reason = "Project 1 stop sign"
                if remaining<=.25:
                    speed = 0.
                    self.stop_since = now if self.stop_since is None else self.stop_since
                    if now-self.stop_since>1.65:
                        self.stop_done=True
                        reason="stop dwell complete"
                        speed=c["junction_speed"]
            ready = not (choice and choice["action"]=="stop" and not self.stop_done)
            if persistent and gate[0]<9.4 and ready:
                if seen_west and not west_blocked:
                    self.route = "diversion"
                    active = west
                    front = corridor_vehicle(data["vehicles"],west)
                    reason = "visible persistent blockage, west corridor open"
                else:
                    speed = min(speed,math.sqrt(2*1.05*max(0.,gate[0]-4.55)))
                    reason = "waiting to verify an alternate route"
                    if gate[0]<4.8 and west_blocked:
                        self.terminal = "blocked"
                        reason = "north and west corridors visibly blocked"
            elif gate[0]<6.15 and ready and not persistent:
                self.route = "direct"
                active = direct
                reason = "north corridor selected"
        if front is not None:
            distance = max(0., float(front["xy"][0])-FRONT-c["bbox_range_margin"])
            self.last_gap = now,distance
        elif (self.last_gap is not None and now-self.last_gap[0]<
              (1.6 if self.last_gap[1]<7. else .55)):
            elapsed = now-self.last_gap[0]
            distance = max(0.,self.last_gap[1]-elapsed*self.memory.speed)
        self.desired_gap = (c["standstill_gap"]+self.memory.speed*c["following_time"]
                            +self.memory.speed*c["delay"])
        if distance is not None:
            # Solves d = standstill + time*v + v²/(2*a) with zero lead speed.
            t = c["following_time"] + c["delay"]
            brake = c["braking"]
            safe = max(0., math.sqrt((brake*t)**2
                                     +2*brake*max(distance-c["standstill_gap"],0.))-brake*t)
            if safe<speed and (distance<self.desired_gap+4.0 or front is not None):
                speed = safe
                reason = "following camera-ranged vehicle" if safe>.14 else "waiting behind vehicle"
        goal = self.memory.landmark(c["goal_marker"])
        if goal is not None and self.route!="entry" and 0. < goal[0]<12. and abs(goal[1])<2.:
            remaining = goal[0]-3.95
            allowed = math.sqrt(2*.82*max(0.,remaining-.24))
            if allowed<speed:
                speed,reason = allowed,"braking for Parcel Bay landmark"
            if remaining<.32:
                self.terminal="arrived"
                reason="Parcel Bay landmark reached"
        target = None
        support = 0
        steering = self.command[1]
        current_max = sum(1 for i,_,_ in data["markers"] if
                          c[self.route][0]<=i<=c[self.route][1] or
                          (self.route!="entry" and c["arrival"][0]<=i<=c["arrival"][1])
                          or (self.route=="entry" and downstream_gate is not None
                              and entry_exit[0]<=i<=entry_exit[1]))
        if active is not None:
            delta,support = boundary_adjustment(active,data["ridges"])
            path = extended(active, 8., 0.)
            _,at,_ = nearest(path,np.zeros(2))
            look = max(4.15, min(5.7, 3.85+ self.memory.speed*.50))
            target = point_at(path,at+look)
            target[1] += delta
            if target[0]>1.:
                steering = float(np.clip(math.atan2(2*WHEELBASE*target[1],
                                                     float(target@target)),-.64,.64))
                if abs(steering)>.16:
                    speed = min(speed,c["junction_speed"]+.12)
                if support<4 and (current_max<2 or self.route=="entry"):
                    speed = min(speed,1.4)
                    if reason=="left-lane cruise":
                        reason = "reduced lane marking support"
            else:
                speed,reason = 0.,"road corridor behind camera"
        else:
            speed,reason = 0.,"lost road corridor"
        if current_max<1 and active is not None:
            last = max([self.memory.points[i][1] for i in self.memory.points if
                        c[self.route][0]<=i<=c[self.route][1] or
                        (self.route!="entry" and c["arrival"][0]<=i<=c["arrival"][1])],
                       default=-math.inf)
            if now-last>3.3:
                speed,reason = 0.,"stale road corridor"
            else:
                speed = min(speed,1.35)
        if (self.route!="entry" and distance is not None and distance<c["standstill_gap"]+1.5
                and self.memory.speed<.28 and speed<.24):
            if self.stopped_for_hazard_at is None:
                self.stopped_for_hazard_at=now
            elif now-self.stopped_for_hazard_at>9.:
                self.terminal="blocked_late"
        else:
            self.stopped_for_hazard_at=None
        if self.terminal:
            speed = 0.
            reason = {
                "arrived": "Parcel Bay landmark reached",
                "blocked": "north and west corridors visibly blocked",
                "blocked_late": "persistent obstruction beyond the last legal diversion",
            }[self.terminal]
        self.command = (speed,steering)
        return dict(command=[speed,steering], reason=reason, terminal=self.terminal,
                    route=self.route, sign=choice, evidence=self.sign.last_evidence,
                    sign_active=self.route=="entry" and not self.stop_done,
                    stop_done=self.stop_done, gate=None if gate is None else float(gate[0]),
                    gate_reacquired=downstream_gate is not None,
                    goal=None if goal is None else goal.tolist(), gap=distance,
                    desired_gap=self.desired_gap, visual_motion_fit_m=self.memory.fit_error,
                    persistent=bool(persistent), west_blocked=west_blocked, west_visible=seen_west,
                    boundary_samples=support, targets=[] if target is None else target.tolist())
