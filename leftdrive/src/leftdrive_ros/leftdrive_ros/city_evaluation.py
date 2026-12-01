"""Independent truth scoring and driver-view recording."""
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np
import rclpy
from gazebo_msgs.msg import ModelStates
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String

from .city_map import RoadMap
from .behavior import FRONT
from .evaluator import angle, annotate, rects_overlap
from .nodes import CAMERA_TOPIC, OBSERVATIONS_TOPIC, STATUS_TOPIC, stamp


def extract(msg):
    return {name:np.array([pose.position.x,pose.position.y,angle(pose.orientation)])
            for name,pose in zip(msg.name,msg.pose) if name=="ego" or name.startswith(("traffic_","barrier_"))}


class CityScore(Node):
    def __init__(self):
        super().__init__("leftdrive_city_evaluator")
        cv2.setNumThreads(2)
        self.out=Path(self.declare_parameter("output","").value)
        self.maximum=float(self.declare_parameter("timeout",270.).value)
        self.stop_on_terminal=self.declare_parameter("stop_on_terminal",True).value
        self.record=self.declare_parameter("record",True).value
        self.truth=json.loads((self.out/"truth.json").read_text())
        self.map=RoadMap(**json.loads((self.out/"city_map.json").read_text()))
        self.signal_approaches=[]
        for name,entry in self.truth.get("signals",{}).items():
            direction=self.map.direction(*name.split("-"))
            self.signal_approaches.append((name,np.asarray(entry["stop"]),direction,entry["lamps"]))
        self.signal_crossings=[]
        self.signal_waits={}
        self.states={}
        self.last=None
        self.last_pose=None
        self.start_wall=time.monotonic()
        self.first_stamp=None
        self.finished=False
        self.terminal_stamp=None
        self.min_gap=None
        self.contacts=set()
        self.guard=[]
        self.routes=[]
        self.events={}
        self.bypass_frames=0
        self.recoveries=0
        self.traveled=0.
        self.frames=[]
        self.max_displacement={}
        self.initial_traffic={}
        self.images={}
        self.observations={}
        self.file=(self.out/"frames.jsonl").open("w",buffering=1)
        self.trajectory=(self.out/"trajectory.jsonl").open("w",buffering=1)
        self.video_frame=0
        self.video=None
        self.raw=None
        if self.record:
            spec=cv2.VideoWriter_fourcc(*"mp4v"),10,(960,540)
            self.video=cv2.VideoWriter(str(self.out/"driver.mp4"),*spec)
            self.raw=cv2.VideoWriter(str(self.out/"rgb.mp4"),*spec)
            if not self.video.isOpened() or not self.raw.isOpened():
                raise RuntimeError("Couldn't create city replay videos")
            self.create_subscription(CompressedImage,CAMERA_TOPIC,self.image,4)
        self.create_subscription(ModelStates,"/truth/model_states",self.state,3)
        self.create_subscription(String,"/leftdrive/contact_guard",self.contact,10)
        self.create_subscription(String,OBSERVATIONS_TOPIC,self.observation,10)
        self.create_subscription(String,STATUS_TOPIC,self.status,10)
        self.create_timer(.25,self.done,clock=Clock(clock_type=ClockType.STEADY_TIME))

    def state(self,msg):
        self.states=extract(msg)
        if "ego" not in self.states:
            return
        point=self.states["ego"]
        heading=np.array([math.cos(point[2]),math.sin(point[2])])
        t=self.get_clock().now().nanoseconds/1e9
        if self.last_pose is not None:
            self.traveled+=float(np.linalg.norm(point[:2]-self.last_pose[:2]))
            self.observe_signal_lines(msg,point,heading,t)
        self.last_pose=point
        for name,pose in self.states.items():
            if name=="ego":
                continue
            barrier=name.startswith("barrier_")
            delta=pose[:2]-point[:2]
            if delta@delta<36.:
                actor_center=pose if barrier else [*(pose[:2]+.34355*np.array(
                    [math.cos(pose[2]),math.sin(pose[2])])),pose[2]]
                if rects_overlap(point,actor_center,other=(.23,1.46) if barrier else (2.0,1.07)):
                    self.contacts.add(name)
            if barrier:
                continue
            start=self.initial_traffic.setdefault(name,pose[:2])
            distance=float(np.linalg.norm(start-pose[:2]))
            self.max_displacement[name]=max(distance,self.max_displacement.get(name,0.))
            gap=float(delta@heading)-3.93
            if (0.<gap<32. and abs(heading[0]*delta[1]-heading[1]*delta[0])<1.5 and
                    abs(math.atan2(math.sin(pose[2]-point[2]),math.cos(pose[2]-point[2])))<.52):
                self.min_gap=gap if self.min_gap is None else min(self.min_gap,gap)
        self.trajectory.write(json.dumps(dict(stamp=t,
                                              actors={k:v.tolist() for k,v in self.states.items()}))+"\n")

    def observe_signal_lines(self,msg,point,heading,t):
        front=point[:2]+(FRONT-1.45)*heading
        prev=self.last_pose
        previous=prev[:2]+(FRONT-1.45)*np.array([math.cos(prev[2]),math.sin(prev[2])])
        for name,stop,direction,lamps in self.signal_approaches:
            delta=front-stop
            if delta@delta>9. or heading@direction<.73:
                continue
            ahead=float(delta@direction)
            lateral=abs(direction[0]*delta[1]-direction[1]*delta[0])
            if lateral>1.55:
                continue
            crossed=(previous-stop)@direction<0.<=ahead
            held=-2.6<ahead<0. and np.linalg.norm(point[:2]-prev[:2])<.010
            if not crossed and not held:
                continue
            active=[color for color,(model,z) in lamps.items()
                    if model in msg.name and abs(msg.pose[msg.name.index(model)].position.z-z)<.2]
            phase=active[0] if len(active)==1 else "unknown"
            if crossed:
                self.signal_crossings.append(dict(approach=name,phase=phase,sim_s=t))
            elif phase=="red":
                check=self.signal_waits.setdefault(name,dict(samples=0,closest_front_gap_m=3.))
                check["samples"]+=1
                check["closest_front_gap_m"]=min(check["closest_front_gap_m"],-ahead)

    def contact(self,msg):
        self.guard.append(msg.data)

    def image(self,msg):
        self.images[stamp(msg)]=bytes(msg.data)
        if len(self.images)>36:
            self.images.pop(next(iter(self.images)))

    def observation(self,msg):
        entry=json.loads(msg.data)
        self.observations[entry["stamp"]]=entry
        if len(self.observations)>36:
            self.observations.pop(next(iter(self.observations)))

    def status(self,msg):
        status=json.loads(msg.data)
        self.last=status
        t=status["stamp"]
        if self.first_stamp is None:
            self.first_stamp=t
        if status["terminal"] and self.terminal_stamp is None:
            self.terminal_stamp=t
        for event in status["sign_events"]:
            self.events[event["stamp"]]=event
        if status["route"] and (not self.routes or status["route"]!=self.routes[-1]["route"]):
            self.routes.append(dict(stamp=t,route=status["route"],closed=status["dynamic_closed_edges"]))
        self.frames.append(status["camera_command_sim_ms"])
        self.bypass_frames+=int(status["local_bypass"])
        self.recoveries=status.get("recoveries",0)
        data=self.observations.get(t)
        index=None
        if self.video is not None and data is not None and t in self.images:
            img=cv2.imdecode(np.frombuffer(self.images[t],np.uint8),cv2.IMREAD_COLOR)
            if img is not None:
                self.raw.write(img)
                overlay=img.copy()
                crop=annotate(overlay,data,status)
                if crop:
                    x,y,right,bottom=crop
                    overlay[385:525,805:945]=cv2.resize(img[y:bottom,x:right],(140,140))
                self.video.write(overlay)
                index=self.video_frame
                self.video_frame+=1
        self.file.write(json.dumps(dict(data=data,status=status,video_frame=index,
                                        truth={k:v.tolist() for k,v in self.states.items()}))+"\n")

    def done(self):
        t=self.get_clock().now().nanoseconds/1e9
        terminal_scored=(self.stop_on_terminal and self.terminal_stamp is not None
                         and t-self.terminal_stamp>1.4)
        if terminal_scored or time.monotonic()-self.start_wall>=self.maximum:
            self.finish()

    def finish(self):
        if self.finished:
            return
        self.finished=True
        last=self.last or {}
        destination=last.get("city_goal",self.truth["destination"])
        goal=None if destination=="manual" else self.map.address(destination)[1]
        error=None if self.last_pose is None or goal is None else float(np.linalg.norm(goal-self.last_pose[:2]))
        result=dict(scenario=self.truth["scenario"],destination=destination, start=self.truth["start"],
                    goal=last.get("terminal")=="arrived" and error is not None and error<2.5,
                    terminal=last.get("terminal"),goal_distance_m=error,traveled_m=self.traveled,
                    overlaps=sorted(self.contacts),contact_guard=self.guard,traffic_displacement_m=self.max_displacement,
                    closest_following_gap_m=self.min_gap,route_changes=self.routes,sign_events=list(self.events.values()),
                    signal_crossings=self.signal_crossings,red_signal_stationary=self.signal_waits,
                    local_bypass_frames=self.bypass_frames,turnaround_count=self.recoveries,frames=len(self.frames),
                    duration_sim_s=None if not last else last["stamp"]-self.first_stamp,
                    camera_command_p95_ms=None if not self.frames else float(np.percentile(self.frames,95)),
                    last_reason=last.get("reason"))
        (self.out/"result.json").write_text(json.dumps(result,indent=2)+"\n")
        if self.video is not None:
            self.video.release()
            self.raw.release()
        self.file.close()
        self.trajectory.close()
        if rclpy.ok():
            self.get_logger().info(f"City score saved to {self.out/'result.json'}")


def score_main():
    rclpy.init()
    node=CityScore()
    try:
        while rclpy.ok() and not node.finished:
            rclpy.spin_once(node,timeout_sec=.2)
    except (KeyboardInterrupt,rclpy.executors.ExternalShutdownException):
        pass
    except RuntimeError:
        if rclpy.ok():
            raise
    finally:
        node.finish()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
