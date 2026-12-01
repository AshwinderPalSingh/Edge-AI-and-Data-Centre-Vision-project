"""Destination routing, camera localization and traffic behavior for the city grid."""
from collections import deque
from dataclasses import dataclass, field
import math

import numpy as np

from .behavior import FRONT, WHEELBASE, prior_step, rotation
from .city_map import LANE, left
from .clearance import BYPASS_SPEED, Clearance, PassQuery
from .geometry import Camera, nearest, point_at
from .sign_rules import END_SPEED, HAZARDS, SPEED_LIMITS, TURN_ALLOWED, permitted_turns, rule
from .traffic_signals import match_signal


def angle_difference(a,b):
    return math.atan2(math.sin(a-b), math.cos(a-b))


def maneuver(d,e):
    cross=d[0]*e[1]-d[1]*e[0]
    return "left" if cross>.5 else "right" if cross<-.5 else "straight"


def opposing_lane_preview(data, obstacle_distance):
    markers = [point[0] for _, point, _ in data["markers"] if point[0] > 12. and point[1] < -1.9]
    ridges = [x for x, y in data["ridges"] if x > 12. and -5.9 < y < -2.1]
    return len(ridges) >= 4 and max(markers + ridges, default=0.) >= min(16., max(14., obstacle_distance - .9))


def bypass_conflicts(tracks, points, arrival, direction, lead=None):
    normal = left(direction)
    for track in tracks:
        if track is lead:
            continue
        delta = track.point - points
        lateral = np.abs(delta @ normal)
        forward = delta @ direction
        closing = -track.velocity @ direction
        if np.any((lateral < 1.85) & (forward > -4.) &
                  (forward < np.maximum(4., closing * (arrival + 1.) + 4.))):
            return True
        if np.any(np.linalg.norm(delta + arrival[:, None] * track.velocity, axis=1) < 3.6):
            return True
    return False


class VisualPose:
    """Estimate the rear-axle pose from the single camera, using mapped paint landmarks."""
    def __init__(self, road):
        self.map={int(i):np.asarray(p) for i,p in road.markers.items()}
        self.xy=None
        self.yaw=0.
        self.speed=0.
        self.steer=0.
        self.last_fix=-math.inf
        self.inliers=0
        self.since_fix_m=0.

    def update(self, data, dt, stamp, command):
        self.speed=prior_step(self.speed,command[0],dt)
        self.steer+=float(np.clip(command[1]-self.steer,-1.6*dt,1.6*dt))
        if self.xy is not None:
            delta=self.speed*math.tan(self.steer)*dt/WHEELBASE
            self.xy+=rotation(self.yaw+delta*.5) @ np.array([self.speed*dt,0.])
            self.since_fix_m+=self.speed*dt
            self.yaw+=delta
        visible=[(np.asarray(p),self.map[i]) for i,p,_ in data if i in self.map and p[0]<21.]
        self.inliers=0
        if len(visible)==1 and self.xy is not None and abs(self.steer)<.15 and self.speed<2.4:
            local,world=visible[0]
            correction=world-rotation(self.yaw)@local-self.xy
            if np.linalg.norm(correction)<.95:
                self.xy+=.52*correction
                self.last_fix=stamp
                self.inliers=1
                self.since_fix_m=0.
        if len(visible)<2:
            return
        local,world=(np.asarray(a) for a in zip(*visible))
        best=None
        for i,a in enumerate(local):
            for j in range(i+1,len(local)):
                local_delta=local[j]-a
                global_delta=world[j]-world[i]
                width=np.linalg.norm(global_delta)
                if width<2.8 or abs(np.linalg.norm(local_delta)-width)>.95:
                    continue
                yaw=angle_difference(math.atan2(global_delta[1],global_delta[0]),
                                     math.atan2(local_delta[1],local_delta[0]))
                offsets=world-local@rotation(yaw).T
                residual=np.linalg.norm(offsets-offsets[i],axis=1)
                subset=residual<.66
                center=np.median(offsets[subset],axis=0)
                quality=(int(subset.sum()), -float(np.mean(residual[subset])))
                if self.xy is not None and stamp-self.last_fix<3. and (
                        abs(angle_difference(yaw,self.yaw))>.56 or np.linalg.norm(center-self.xy)>3.7):
                    continue
                if best is None or quality>best[0]:
                    best=quality,subset,yaw
        if best is None or best[0][0]<2:
            return
        _,subset,yaw=best
        a,b=local[subset],world[subset]
        u,v=a-a.mean(axis=0),b-b.mean(axis=0)
        yaw=math.atan2(float(np.sum(u[:,0]*v[:,1]-u[:,1]*v[:,0])),float(np.sum(u*v)))
        pose=np.mean(b-a@rotation(yaw).T,axis=0)
        alpha=.56 if self.xy is not None and stamp-self.last_fix<.42 else 1.
        self.xy=pose if self.xy is None else (1-alpha)*self.xy+alpha*pose
        self.yaw+=alpha*angle_difference(yaw,self.yaw)
        self.last_fix=stamp
        self.inliers=int(subset.sum())
        self.since_fix_m=0.


@dataclass
class Track:
    point: np.ndarray
    stamp: float
    first: float
    count: int = 1
    kind: str = "vehicle"
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2))
    origins: deque = field(default_factory=lambda: deque(maxlen=10))
    stationary_since: float = None

    def update(self, p, now):
        elapsed=now-self.stamp
        self.origins.append((now,p))
        if elapsed>.03:
            self.point=.57*p+.43*(self.point+self.velocity*elapsed)
        if len(self.origins)>2 and self.origins[-1][0]-self.origins[0][0]>.48:
            times, locations=zip(*self.origins)
            ts=np.asarray(times)-times[0]
            vs=np.asarray(locations)
            vel=np.sum((ts-ts.mean())[:,None]*(vs-vs.mean(axis=0)),axis=0)/np.sum((ts-ts.mean())**2)
            if np.linalg.norm(vel)<10.:
                self.velocity=.65*self.velocity+.35*vel
            if np.linalg.norm(self.velocity)>.73:
                self.stationary_since=None
            elif self.stationary_since is None:
                self.stationary_since=now
        self.stamp=now
        self.count+=1


class CityDriver:
    def __init__(self, road, destination, classes, rule_mode="consensus", clearance_mode="legacy",
                 detectability=None, oncoming_speed=4.6):
        self.road=road
        self.classes=classes
        self.loc=VisualPose(road)
        self.destination=destination
        self.rule_mode=rule_mode
        self.edge=None
        self.route=None
        self.stamp=None
        self.command=(0.,0.)
        self.tracks=[]
        self.signs=[]
        self.sign_events=[]
        self.edge_rules={}
        self.blocked={}
        self.temporary_closures=set()
        self.forbidden=set()
        self.stop_since=None
        self.stay_since=None
        self.hazard_since=None
        self.stop_bars={}
        self.served=set()
        self.limit=6.3
        self.no_pass=False
        self.bypass=None
        self.recovery_decision=None
        self.pass_edge=None
        self.pass_seen=-math.inf
        self.turning=None
        self.recoveries=0
        self.near_path=[]
        self.terminal=None
        self.blocked_at=-math.inf
        self.signal_edge=None
        self.signal_frame={}
        self.signal_vote=None
        self.signal_hits=0
        self.signal_seen=-math.inf
        self.signal_green=-math.inf
        self.signal_clearing=False
        self.camera=Camera()
        self.clearance_mode=clearance_mode
        self.clearance=None if clearance_mode=="legacy" else Clearance(detectability,self.camera)
        self.clearance_report=None
        self.oncoming_speed=oncoming_speed

    def set_destination(self, name):
        try:
            self.road.address(name)
        except ValueError:
            return False
        self.destination=name
        if self.route is None or self.edge is None or self.loc.xy is None or (
                (self.road.xy[self.edge[1]]-self.loc.xy)@self.road.direction(*self.edge)>8.4
                or len(self.route)<=2):
            self.route=None
        self.terminal=None
        self.stay_since=None
        self.hazard_since=None
        return True

    def traffic(self, vehicles, now):
        self.tracks=[t for t in self.tracks if now-t.stamp<2.0]
        available=list(self.tracks)
        for box in sorted(vehicles,key=lambda x:-x["confidence"]):
            loc=box.get("xy")
            if loc is None or not 3.9<loc[0]<39. or abs(loc[1])>16. or box["confidence"]<.17:
                continue
            kind=box.get("kind","vehicle")
            point=self.loc.xy+rotation(self.loc.yaw)@np.array(loc)
            matches=sorted(
                [(float(np.linalg.norm(t.point+t.velocity*(now-t.stamp)-point)),i)
                 for i,t in enumerate(available) if t.kind==kind])
            if matches and matches[0][0]<max(1.55,loc[0]*.11):
                track=available.pop(matches[0][1])
                track.update(point,now)
            else:
                track=Track(point,now,now,kind=kind)
                track.origins.append((now,point))
                self.tracks.append(track)

    def collect_signs(self, data, now):
        a,b=self.edge
        direction=self.road.direction(a,b)
        origin=self.road.lane_point(a,b,0.)
        vec=rotation(self.loc.yaw)
        ego=(self.loc.xy-origin)@direction
        for detection in data:
            p=self.loc.xy+vec@np.array(detection["xy"])
            offset=(p-origin)@left(direction)
            along=(p-origin)@direction
            observed_edge=self.edge
            # A visible prohibition at the mouth of an outgoing street belongs
            # to that street. It is never injected from the simulation map.
            if detection["label"] in ("15","17") and detection["confidence"]>.47:
                candidates=[]
                for c in self.road.neighbours[b]:
                    if c==a:
                        continue
                    branch=self.road.direction(b,c)
                    delta=p-self.road.lane_point(b,c,0.)
                    station=float(delta@branch)
                    shoulder=float(delta@left(branch))
                    if 2.<station<15.3 and 1.02<shoulder<2.85:
                        candidates.append((abs(shoulder-1.88),c,station))
                if candidates:
                    _,c,along=min(candidates)
                    observed_edge=(b,c)
            if observed_edge==self.edge and not (
                    1.03<offset<2.85 and 2.<along<self.road.length(a,b)+.25 and
                    2.2<along-ego<20.5):
                continue
            possible=[item for item in self.signs if item["edge"]==observed_edge
                      and abs(item["along"]-along)<3.6]
            if possible:
                track=min(possible,key=lambda t:abs(t["along"]-along))
            else:
                track=dict(edge=observed_edge,along=float(along),prob=deque(maxlen=7),
                           committed=False,stamp=now,box=detection["box"])
                self.signs.append(track)
            if track["stamp"]==now and track["prob"]:
                continue
            track["prob"].append(detection["probs"])
            track["stamp"]=now
            track["box"]=detection["box"]
            track["along"]=.65*track["along"]+.35*float(along)
        for track in self.signs:
            if (track["committed"] or now-track["stamp"]>.7
                    or len(track["prob"])<2):
                continue
            probs=np.mean(track["prob"],axis=0)
            ranked=np.argsort(probs)[::-1]
            i=ranked[0]
            label,p=self.classes[i],float(probs[i])
            threshold=.44 if label in (set(SPEED_LIMITS)|set(TURN_ALLOWED)|{"25","38","39"}) else .51
            if p<threshold:
                continue
            track["committed"]=True
            sign_edge=track["edge"]
            if sign_edge!=self.edge and label not in ("15","17"):
                continue
            if any(previous["label"]==label and abs(previous["along"]-track["along"])<7.0
                   for previous in self.edge_rules.get(sign_edge,[])):
                continue
            event=dict(label=label,action=rule(label),probability=p,relevance=1.,
                       edge=list(sign_edge),along=track["along"],stamp=now,box=track["box"])
            if label in TURN_ALLOWED:
                event["allowed_turns"]=sorted(permitted_turns(self.classes,probs,self.rule_mode))
                event["turn_hypotheses"]=[(self.classes[j],float(probs[j])) for j in ranked[:5]]
            self.sign_events.append(event)
            self.edge_rules.setdefault(sign_edge,[]).append(event)
            if label in ("15","17"):
                self.forbidden.add(sign_edge)
                continue
            if label in END_SPEED:
                self.limit=6.3
                if label=="32":
                    self.no_pass=False
            elif label in SPEED_LIMITS:
                self.limit=min(6.3,SPEED_LIMITS[label]/3.6)
            elif label in ("9","41"):
                self.no_pass=label=="9"

    def observe_stop_bar(self, edge, painted, event):
        a,b=edge
        origin=self.road.lane_point(a,b,0.)
        direction=self.road.direction(a,b)
        rotation_to_world=rotation(self.loc.yaw)
        estimates=[]
        for u,v in painted:
            p,q=(self.loc.xy+rotation_to_world@np.asarray(sample) for sample in (u,v))
            center=(p+q)/2-origin
            if abs((q-p)@direction)<.60 and abs(center@left(direction))<.59:
                position=float(center@direction)
                if abs(position-event["along"]-2.85)<5.0:
                    estimates.append(position)
        if estimates:
            measured=max(estimates)
            previous=self.stop_bars.get(edge,measured)
            self.stop_bars[edge]=.7*measured+.3*previous
        return self.stop_bars.get(edge,event["along"]+2.85)

    def choose_route(self, edge, now):
        a,b=edge
        legal=set(self.road.neighbours[b])-{a}
        d=self.road.direction(a,b)
        for event in self.edge_rules.get(edge,[]):
            k=event["label"]
            if k in TURN_ALLOWED:
                allowed=event["allowed_turns"]
                legal={c for c in legal if maneuver(d,self.road.direction(b,c)) in allowed}
            elif k=="40":
                legal.clear()
        gate=float((self.road.xy[b]-self.loc.xy)@d)
        for c in legal:
            if not 7.<gate<30.:
                continue
            branch=self.road.direction(b,c)
            origin=self.road.lane_point(b,c,0.)
            nearby=[
                t for t in self.tracks if t.count>=2 and now-t.stamp<1.15
                and 5.2<(t.point-origin)@branch<28.
                and abs((t.point-origin)@left(branch))<(1.95 if t.kind=="barrier" else 1.35)
            ]
            exit_edge=(b,c)
            if any(t.kind=="barrier" for t in nearby):
                self.blocked[exit_edge]=now
                self.temporary_closures.discard(exit_edge)
            elif any(t.count>=3 and t.stationary_since is not None and
                     now-t.stationary_since>(3.2 if self.road.signals else 1.)
                     for t in nearby):
                if exit_edge not in self.blocked or exit_edge in self.temporary_closures:
                    self.blocked[exit_edge]=now
                    self.temporary_closures.add(exit_edge)
            elif exit_edge in self.temporary_closures and any(t.velocity@branch>.95 for t in nearby):
                self.blocked.pop(exit_edge,None)
                self.temporary_closures.discard(exit_edge)
        self.blocked={key:obs for key,obs in self.blocked.items()
                      if now-obs<(19. if key in self.temporary_closures else 90.)}
        self.temporary_closures.intersection_update(self.blocked)
        return self.road.search(edge,self.destination,set(self.blocked)|self.forbidden,legal,here=self.loc.xy)

    def brake_limit(self, gap):
        standstill,delay,decel=2.25,1.58,1.7
        return max(0.,math.sqrt((decel*delay)**2+2*decel*max(0.,gap-standstill))-decel*delay)

    def signal_limit(self, edge, gate, data, crosses_line, speed, reason):
        """Stop before the paint unless this approach has fresh green evidence."""
        if self.signal_edge!=edge:
            self.signal_edge=edge
            self.signal_vote=None
            self.signal_hits=0
            self.signal_seen=-math.inf
            self.signal_green=-math.inf
            self.signal_clearing=False
        self.signal_frame={}
        head=self.road.signals.get("-".join(edge))
        if not head or not crosses_line or gate>36.:
            return speed,reason
        now=data["stamp"]
        local=rotation(-self.loc.yaw)@(np.asarray(head["head"])-self.loc.xy)
        observed=match_signal(self.camera,data.get("lamps",[]),local)
        if observed:
            phase=observed["phase"]
            self.signal_hits=self.signal_hits+1 if phase==self.signal_vote and now-self.signal_seen<.9 else 1
            self.signal_vote,self.signal_seen=phase,now
        phase=self.signal_vote if now-self.signal_seen<=.65 else None
        permitted=phase=="green" and self.signal_hits>=2
        if permitted:
            self.signal_green=now
        gap=gate-head["stop_setback"]-FRONT
        amber_clear=phase=="amber" and now-self.signal_green<1.3 and self.loc.speed>.45 and (
            gap<.40*self.loc.speed+self.loc.speed**2/(2*2.1)+.22)
        if (permitted and gap<.18) or amber_clear:
            self.signal_clearing=True
        active=phase if phase and (phase!="green" or permitted) else "unconfirmed"
        self.signal_frame=dict(junction=edge[1],approach=list(edge),phase=active,gap_m=float(gap),
                               clearing=self.signal_clearing,box=observed["box"] if observed else None)
        if self.signal_clearing or permitted:
            return speed,reason
        deceleration=1.45
        delay=max(.42,data.get("observation_age",0.)+.18)
        reaction=deceleration*delay
        safe=math.sqrt(reaction*reaction+2*deceleration*max(0.,gap-1.15))-reaction
        if safe<=speed:
            return safe,f"traffic light {edge[1]} {active}: {'holding' if safe<.10 else 'braking'}"
        return speed,reason

    @staticmethod
    def stationary_obstacle(track, now, duration):
        return track.count>=2 and now-track.stamp<1.0 and (
            (track.kind=="barrier" and now-track.first>=.22) or
            (track.stationary_since is not None and now-track.stationary_since>=duration
             and np.linalg.norm(track.velocity)<.85))

    def both_lanes_blocked(self, lead, now):
        if lead is None or not self.stationary_obstacle(lead,now,2.2):
            return False
        direction=self.road.direction(*self.edge)
        lateral=left(direction)
        origin=self.road.lane_point(*self.edge,0.)
        return any(track is not lead and self.stationary_obstacle(track,now,2.2)
                   and abs((track.point-lead.point)@direction)<6.
                   and abs((track.point-origin)@lateral+2*LANE)<1.55
                   for track in self.tracks)

    def local_bypass(self, path, arc, lead, lead_arc, data, now, gate):
        direction=self.road.direction(*self.edge)
        def conflicts(start, finish):
            stations=np.linspace(start,finish,16)
            opposite=np.asarray([point_at(path,distance) for distance in stations])-2*LANE*left(direction)
            return bypass_conflicts(self.tracks,opposite,np.maximum(0.,stations-arc)/2.2,direction,lead)

        if self.bypass is None:
            if self.no_pass or lead is None:
                return path
            distance=lead_arc-arc
            if gate-distance<19. or distance>32.:
                return path
            if lead.count>=2 and (lead.kind=="barrier" or np.linalg.norm(lead.velocity)<.90):
                self.pass_edge,self.pass_seen=self.edge,now
            if self.pass_edge!=self.edge or now-self.pass_seen>2.1:
                return path
            self.recovery_decision="keeping room to pass the obstacle"
            if (not 13.4<distance<25.5 or self.loc.inliers<2 or lead.count<3
                    or not self.stationary_obstacle(lead,now,.85)):
                return path
            visible=opposing_lane_preview(data,distance)
            occupied=conflicts(arc+5.,lead_arc+12.)
            finish=lead_arc+15.5
            if self.clearance is not None:
                origin=point_at(path,arc)
                query=PassQuery(origin,direction,-2*LANE,5.,finish-arc-3.,finish-arc,
                                self.oncoming_speed,gate)
                self.clearance_report=self.clearance.assess(
                    query,now+max(0.,data.get("observation_age",0.)),occupied)
                self.clearance_report.update(baseline_clear=visible and not occupied, mode=self.clearance_mode)
            if not visible:
                self.recovery_decision="waiting for camera visibility to pass"
                return path
            if occupied:
                self.recovery_decision="waiting for oncoming traffic before passing"
                return path
            if self.clearance_mode=="gate" and self.clearance_report["state"]!="clear":
                self.recovery_decision="waiting for sufficient RGB clearance to pass"
                return path
            self.bypass=(self.edge,arc,arc+10.,lead_arc+5.5,finish,direction,point_at(path,finish))
            self.recovery_decision=None
        edge,start,merge,clear,finish,direction,endpoint=self.bypass
        if edge!=self.edge or (self.loc.xy-endpoint)@direction>-.3:
            self.bypass=None
            return path
        sample=np.r_[0,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))]
        def smooth(t):
            t=np.clip(t,0,1)
            return t*t*(3-2*t)
        shift=smooth((sample-start)/(merge-start))-smooth((sample-clear)/(finish-clear))
        if conflicts(max(arc+2.,start+5.),max(arc+2.,finish-2.)):
            lateral=(self.loc.xy-point_at(path,arc))@left(direction)
            if arc<merge and lateral>-.75:
                self.bypass=None
                self.recovery_decision="waiting for oncoming traffic before passing"
                return path
            self.recovery_decision="braking for oncoming traffic during bypass"
        return path-shift[:,None]*(2*LANE*left(direction))

    def start_turnaround(self, edge, data, now, block_in_lane=False):
        path=self.road.turnaround_path(edge)
        if path is None or edge in self.blocked:
            return False
        if not block_in_lane and not any(a==edge[1] for a,_ in self.blocked):
            return False
        reverse=edge[::-1]
        if not self.road.search(reverse,self.destination,set(self.blocked)|self.forbidden|{edge},
                                here=path[-1]):
            return False
        if sum(700<=key<750 or key>=900 for key,_,_ in data["markers"])<2:
            return False
        anchor=self.road.lane_point(*edge,self.road.turnarounds["-".join(edge)])
        if (anchor-self.loc.xy)@self.road.direction(*edge)<-.8:
            return False
        self.turning=(path,edge)
        self.bypass=None
        self.route=None
        self.blocked[edge]=now
        return True

    def turnaround(self):
        path,edge=self.turning
        _,arc,_=nearest(path,self.loc.xy)
        self.near_path=path[::4].tolist()
        reverse=self.road.direction(*edge[::-1])
        heading=rotation(self.loc.yaw)[:,0]
        if (path[-1]-self.loc.xy)@reverse<1.5 and heading@reverse>.93:
            self.edge=edge[::-1]
            self.served.discard(self.edge)
            self.turning=None
            self.recoveries+=1
            self.stop_since=None
            self.stay_since=None
            return self.status(reason="turnaround complete, replanning from opposite lane")
        speed=1.65
        for track in self.tracks:
            offset,ahead,_=nearest(path,track.point+track.velocity*.9)
            if offset<2.1 and -.8<ahead-arc<8.:
                speed=min(speed,self.brake_limit(max(0.,ahead-arc-FRONT)))
        target=point_at(path,arc+2.35)
        local=rotation(-self.loc.yaw)@(target-self.loc.xy)
        steer=math.atan2(2*WHEELBASE*local[1],float(local@local))
        return self.status(speed,float(np.clip(steer,-.63,.63)),
                           "camera-guided U-turn in marked bay" if speed>.1 else
                           "waiting for turnaround corridor to clear",local)

    def status(self, speed=0., steer=0., reason="", target=None, gap=None):
        self.command=(float(speed),float(steer))
        return dict(command=list(self.command),reason=reason,terminal=self.terminal,
                    route=" / ".join(self.route or []),sign=self.sign_events[-1] if self.sign_events else None,
                    evidence=[],targets=[] if target is None else target.tolist(),gap=gap,
                    city_edge=self.edge,city_pose=None if self.loc.xy is None else
                    [*self.loc.xy.tolist(),float(self.loc.yaw)],city_goal=self.destination,
                    localized_landmarks=self.loc.inliers,sign_events=self.sign_events[-15:],
                    dynamic_closed_edges=[list(e) for e in self.blocked],
                    sign_closed_edges=[list(e) for e in sorted(self.forbidden)],
                    speed_limit_kmh=3.6*self.limit,local_bypass=self.bypass is not None,
                    local_path=self.near_path,recoveries=self.recoveries,
                    obstacle_recovery=self.recovery_decision,
                    camera_clearance=self.clearance_report,
                    traffic_signal=self.signal_frame,
                    obstacle_tracks=[dict(x=float(t.point[0]),y=float(t.point[1]),kind=t.kind,
                                          vx=float(t.velocity[0]),vy=float(t.velocity[1]))
                                     for t in self.tracks if t.count>=2])

    def update(self, data):
        now=data["stamp"]
        self.near_path=[]
        self.recovery_decision=None
        self.clearance_report=None
        self.signal_frame={}
        dt=.083 if self.stamp is None else min(.42,max(0.,now-self.stamp))
        self.stamp=now
        self.loc.update(data["markers"],dt,now,self.command)
        fix_age=now-self.loc.last_fix
        lane_ridges=sum(1 for x,y in data["ridges"] if 4.5<x<13 and 1.<abs(y)<5.5)
        recoverable=(self.edge is not None and lane_ridges>=12 and self.loc.since_fix_m<6.0
                     and fix_age<14.0)
        if self.turning is not None and self.loc.since_fix_m<3.0 and fix_age<4.0:
            recoverable=True
        if self.loc.xy is None or (fix_age>2.5 and not recoverable):
            return self.status(reason="waiting for camera localization")
        self.traffic(data["vehicles"],now)
        if self.clearance is not None:
            self.clearance.observe(data,self.loc.xy,self.loc.yaw)
        if self.destination=="manual":
            return self.status(reason="use 2D Goal Pose in RViz to give the rover a destination")
        if self.terminal=="arrived":
            return self.status(reason=f"destination {self.destination} reached")
        if self.terminal=="blocked":
            if now-self.blocked_at<2.6:
                return self.status(reason="route blocked, checking for an opening")
            self.terminal=None
        if self.turning is not None:
            return self.turnaround()
        heading=rotation(self.loc.yaw)[:,0]
        if self.edge is None:
            self.edge=self.road.infer_edge(self.loc.xy,heading)
            if self.edge is None:
                return self.status(reason="camera pose does not match a directed lane")
        a,b=self.edge
        d=self.road.direction(a,b)
        gate=float((self.road.xy[b]-self.loc.xy)@d)
        if self.route and len(self.route)>2:
            c=self.route[2]
            outgoing=self.road.direction(b,c)
            if (self.loc.xy-self.road.xy[b])@outgoing>5.6 and heading@outgoing>.80:
                self.edge=(b,c)
                self.served.discard(self.edge)
                self.route=self.route[1:]
                self.stop_since=None
                a,b=self.edge
                d=self.road.direction(a,b)
                gate=float((self.road.xy[b]-self.loc.xy)@d)
        self.collect_signs(data["signs"],now)
        restricted_exit=(self.route is not None and len(self.route)>2 and
                         (b,self.route[2]) in self.forbidden and gate>6.0 and heading@d>.96)
        if gate>8.4 or self.route is None or restricted_exit:
            proposal=self.choose_route(self.edge,now)
            if proposal!=self.route:
                self.bypass=None
            self.route=proposal
        if not self.route:
            if self.start_turnaround(self.edge,data,now):
                return self.turnaround()
            if gate>9.8:
                path=self.road.route_path([a,b])
                _,arc,_=nearest(path,self.loc.xy)
                target=point_at(path,arc+4.0)
                local=rotation(-self.loc.yaw)@(target-self.loc.xy)
                steer=math.atan2(2*WHEELBASE*local[1],float(local@local))
                speed=min(1.25,max(0.,.64*(gate-9.5)))
                for track in self.tracks:
                    offset,along,_=nearest(path,track.point)
                    if offset<1.72 and along>arc+2.4:
                        speed=min(speed,self.brake_limit(max(0.,along-arc-FRONT)))
                speed,reason=self.signal_limit(self.edge,gate,data,True,speed,
                                             "approaching decision point with no permitted exit")
                return self.status(speed,steer,reason,local)
            self.stay_since=now if self.stay_since is None else self.stay_since
            if now-self.stay_since>8.:
                self.terminal="blocked"
                self.blocked_at=now
            return self.status(reason="no safe route after waiting" if self.terminal else
                               "waiting for a legal visible exit")
        self.stay_since=None
        target_edge,goal,_=self.road.address(self.destination)
        path=self.road.route_path(self.route,goal-1.45*self.road.direction(*target_edge))
        _,arc,_=nearest(path,self.loc.xy)
        range_path=[]
        for track in self.tracks:
            if track.count<2 and now-track.first<.1:
                continue
            delta=track.point-self.loc.xy
            if delta@heading<3.25 or np.linalg.norm(delta)>42.:
                continue
            off,along,_=nearest(path,track.point)
            if off<(1.95 if track.kind=="barrier" else 1.65) and along>arc+2.:
                range_path.append((along,track))
        lead_arc,lead=min(range_path,key=lambda item:item[0]) if range_path else (math.inf,None)
        full_block=self.both_lanes_blocked(lead,now)
        if full_block and self.bypass is None:
            self.recovery_decision="both lanes blocked, looking for a turnaround"
        else:
            path=self.local_bypass(path,arc,lead,lead_arc,data,now,gate)
        if self.bypass is None and lead is not None:
            approach_space=gate-(lead_arc-arc)
            needs_turnaround=full_block or self.no_pass or approach_space<19.
            if (needs_turnaround and lead_arc-arc<27.
                    and self.stationary_obstacle(lead,now,2.2)
                    and "-".join(self.edge) not in self.road.signals):
                if self.start_turnaround(self.edge,data,now,block_in_lane=True):
                    self.recovery_decision=("turning around because both lanes are blocked" if full_block
                                            else "turning around before a blocked lane")
                    return self.turnaround()
        _,arc,_=nearest(path,self.loc.xy)
        self.near_path=[point_at(path,at).tolist() for at in np.arange(arc,arc+24.,1.2)]
        target=point_at(path,arc+max(3.8,min(7.7,4.2+self.loc.speed*.55)))
        travel=(self.loc.xy-self.road.lane_point(a,b,0.))@d
        if self.bypass is None and gate>13.:
            for event in self.edge_rules.get(self.edge,[]):
                if event["label"] in ("38","39") and -7.<event["along"]-travel<11.:
                    wiggle=.58 if event["label"]=="39" else -.62
                    target+=wiggle*left(d)*min(1.,(event["along"]-travel+7.)/3.)
        local=rotation(-self.loc.yaw)@(target-self.loc.xy)
        steer=float(np.clip(math.atan2(2*WHEELBASE*local[1],float(local@local)),-.63,.63))
        speed=self.limit
        reason="following marked left lane"
        if gate<17. and len(self.route)>2:
            speed=min(speed,2.10 if abs(steer)>.13 else 3.15)
            reason=f"approaching junction {b} to {self.route[2]}"
        if fix_age>.6:
            speed=min(speed, .88 if fix_age>2.5 else 1.2)
            reason="reduced camera localization support"
        origin=self.road.lane_point(a,b,0.)
        progress=(self.loc.xy-origin)@d
        for event in self.edge_rules.get(self.edge,[]):
            k=event["label"]
            if k in HAZARDS and -4 < event["along"]-progress<37.:
                speed=min(speed,2.65)
                reason=f"caution for {rule(k)}"
            if k in ("38","39") and -6. < event["along"]-progress<24. and self.bypass is None:
                speed=min(speed,2.2)
                reason=f"keeping to the permitted side, {rule(k)}"
            if k in ("13","14") and self.edge not in self.served:
                painted=self.observe_stop_bar(self.edge,data.get("stop_bars",[]),event)
                remaining=painted-FRONT-.48-progress
                if k=="13":
                    speed=min(speed,1.15 if remaining<10 else 2.4)
                    reason="Project 1 yield"
                else:
                    speed=min(speed,math.sqrt(2*1.35*max(0.,remaining-.23)))
                    reason="Project 1 STOP"
                    if remaining<=.40 and self.loc.speed<.23:
                        self.stop_since=now if self.stop_since is None else self.stop_since
                        if now-self.stop_since>=1.25:
                            self.served.add(self.edge)
                            speed=min(2.,self.limit)
                            reason="Project 1 STOP dwell complete"
        clearance=None
        for track in self.tracks:
            delta=track.point-self.loc.xy
            distance=float(np.linalg.norm(delta))
            if delta@heading<2.8 or distance>45.:
                continue
            off,future,_=nearest(path,track.point)
            ahead=future-arc
            if off<1.72 and ahead>2.4:
                gap=max(0.,ahead-FRONT-.52)
                clearance=gap if clearance is None else min(clearance,gap)
            if gate<15 and len(self.route)>2 and abs(delta@left(d))>1.85:
                for t in (.8,1.55,2.3):
                    predicted=track.point+t*track.velocity
                    ego=point_at(path,arc+max(1.4,min(3.4,speed))*t+1.45)
                    if np.linalg.norm(predicted-ego)<3.85 and distance<20.:
                        speed=0.
                        reason="yielding to crossing traffic"
                        break
        if clearance is not None and self.brake_limit(clearance)<speed:
            speed=self.brake_limit(clearance)
            reason="camera-based following gap" if speed>.16 else "waiting behind traffic"
        if self.bypass is not None:
            speed=min(speed,BYPASS_SPEED)
            if clearance is None:
                reason="local plan using clear opposing lane"
            if self.recovery_decision:
                speed=0.
                reason=self.recovery_decision
        elif self.recovery_decision and lead is not None:
            # Reserve enough longitudinal distance to start a feasible lateral shift.
            remaining=max(0.,lead_arc-arc-17.)
            speed=min(speed,max(0.,math.sqrt(1.5**2+2.4*remaining)-1.5))
            reason=self.recovery_decision
        if data.get("observation_age",0.)>.50:
            speed=min(speed,2.4)
        if self.edge==target_edge and len(self.route)==2:
            remaining=float((goal-1.45*d-self.loc.xy)@d)
            if remaining<13.:
                speed=min(speed,math.sqrt(2*1.05*max(0.,remaining-.17)))
                reason="braking for "+self.destination
                estimated_center=self.loc.xy+1.45*heading
                if (remaining<.34 and self.loc.speed<.30 and
                        np.linalg.norm(estimated_center-goal)<2.05):
                    self.terminal="arrived"
                    speed=0.
                    reason=f"destination {self.destination} reached"
        if local[0]<.7 and not self.terminal:
            speed=0.
            reason="local path no longer ahead"
        stop=self.road.signals.get("-".join(self.edge))
        crosses_line=len(self.route)>2 or bool(stop and (self.road.xy[b]-goal)@d<
                                                stop["stop_setback"]+FRONT-1.0)
        if not self.terminal:
            speed,reason=self.signal_limit(self.edge,gate,data,crosses_line,speed,reason)
        if self.recovery_decision is None and clearance is not None and clearance<3.2 and speed<.15 and self.loc.speed<.23:
            self.hazard_since=now if self.hazard_since is None else self.hazard_since
            if now-self.hazard_since>=9.:
                self.terminal="blocked"
                self.blocked_at=now
                reason="persistent vehicle in the lane, no safe maneuver"
        else:
            self.hazard_since=None
        return self.status(speed,steer,reason,local,clearance)
