"""Private scorer and camera recorder. Driving nodes never import scenario truth."""
from collections import OrderedDict
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np
import rclpy
from gazebo_msgs.msg import ModelStates
from gazebo_msgs.srv import SetEntityState
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String

from .geometry import Camera, nearest
from .nodes import CAMERA_TOPIC, OBSERVATIONS_TOPIC, STATUS_TOPIC, stamp


def angle(q):
    return math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))


def draw_text(image,text,x,y,scale=.54,color=(255,255,255)):
    cv2.putText(image,text,(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,(16,18,20),4,cv2.LINE_AA)
    cv2.putText(image,text,(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)


def annotate(image,data,status):
    arrived=status.get("terminal")=="arrived" and "city_goal" in status
    for i,_,pixel in data["markers"]:
        u,v=map(int,pixel)
        cv2.circle(image,(u,v),4,(180,255,100),-1)
        draw_text(image,str(i),u+5,v,.39)
    if not arrived:
        for s in data["signs"]:
            x,y,right,bottom=s["box"]
            cv2.rectangle(image,(x,y),(right,bottom),(36,217,254),2)
            draw_text(image,f"P1 {s['label']} {s['confidence']:.2f}",x,y-7,.45)
            if s["foot"]:
                cv2.circle(image,tuple(s["foot"]),3,(36,217,254),2)
    for v in data["vehicles"]:
        x,y,x2,y2=map(int,v["box"])
        cv2.rectangle(image,(x,y),(x2,y2),(246,125,49),2)
        draw_text(image,f"{v['label']} {v['confidence']:.2f}",x,max(15,y-7),.45)
    if status["targets"]:
        uv=Camera().pixel(status["targets"])
        if uv is not None:
            cv2.circle(image,tuple(np.clip(uv,[0,0],[959,539]).astype(int)),8,(0,230,100),2)
    gap="—" if status["gap"] is None else f"{status['gap']:.1f} m"
    s=status["sign"]
    if arrived:
        draw_text(image,"GOAL REACHED",12,30,.94,(128,255,165))
    else:
        draw_text(image,f"{status['route']} | {status['reason']}",12,24,.65)
    draw_text(image,f"{status['command'][0]:.2f} m/s | gap {gap} | {status['stamp']:.2f} s",12,49)
    if "speed_limit_kmh" in status:
        target=status["city_goal"]
        draw_text(image,f"Goal {target} | speed cap {status['speed_limit_kmh']:.0f} km/h",12,73)
    if status["evidence"]:
        best=max(status["evidence"],key=lambda v:v["relevance"])
        draw_text(image,f"Sign evidence P1 {best['label']} {best['probability']:.2f}"
                        f" | approach {best['relevance']:.2f}",12,73)
    if s and not arrived:
        draw_text(image,f"Committed {s['action']} | P1 {s['probability']:.2f}"
                        f" | approach {s['relevance']:.2f}",12,97)
    if status.get("goal_error"):
        draw_text(image,status["goal_error"],12,121,color=(65,150,255))
    clearance=status.get("camera_clearance")
    if clearance:
        color={"clear":(88,248,124),"unknown":(26,203,255),"occupied":(76,91,255)}[clearance["state"]]
        draw_text(image,f"RGB pass check ({clearance['mode']}) {clearance['state'].upper()}  "
                        f"{clearance['temporal']:.2f}  {clearance['reason']}",12,520,.56,color)
    signal=status.get("traffic_signal")
    if signal:
        phase=signal["phase"]
        color={"red":(76,91,255),"amber":(26,203,255),"green":(88,248,124)}.get(phase,(220,224,230))
        draw_text(image,f"Signal {signal['junction']} {phase.upper()} | stop line {signal['gap_m']:.1f} m",
                  12,145,.61,color)
        if signal["box"]:
            x,y,right,bottom=signal["box"]
            cv2.rectangle(image,(x-5,y-5),(right+5,bottom+5),color,2)
    candidate = None
    if data["signs"] and not arrived:
        candidate = max(data["signs"],key=lambda v:v["confidence"])
        if s and status["evidence"]:
            visible=[x for x in status["evidence"] if x["track"]==s["track"]]
            if visible:
                candidate = min(data["signs"],key=lambda v:sum(abs(x-y) for x,y in zip(
                    v["box"],visible[0]["box"])))
    if candidate:
        x,y,x2,y2=candidate["box"]
        # Crops are taken from the unannotated image region by the caller below.
        return candidate["box"]
    return None


def rects_overlap(a,b,other=(2.0,1.07)):
    # Approximate swept traffic contacts using oriented body rectangles.
    def vectors(p):
        c,s=math.cos(p[2]),math.sin(p[2])
        return np.array([c,s]),np.array([-s,c])
    a_axes,b_axes=vectors(a),vectors(b)
    delta=np.array(b[:2])-a[:2]
    for axis in (*a_axes,*b_axes):
        radii=sum(abs(axis@v)*half for v,half in zip((*a_axes,*b_axes),(2.27,.88,*other)))
        if abs(delta@axis)>radii:
            return False
    return True


class Score(Node):
    def __init__(self):
        super().__init__("leftdrive_evaluator")
        cv2.setNumThreads(2)
        self.run=Path(self.declare_parameter("output","").value)
        self.truth=json.loads((self.run/"truth.json").read_text())
        config=Path(self.declare_parameter("config","").value)
        self.config=json.loads(config.read_text())
        self.method=self.declare_parameter("method","geometry").value
        self.maximum=float(self.declare_parameter("timeout",170.).value)
        self.record=self.declare_parameter("record",True).value
        self.finished=False
        self.evidence=(self.run/"frames.jsonl").open("w",buffering=1)
        self.trajectory=(self.run/"trajectory.jsonl").open("w",buffering=1)
        self.images=OrderedDict()
        self.observations=OrderedDict()
        self.frames=[]
        self.last=None
        self.previous=None
        self.collisions=set()
        self.departures=0
        self.departing=False
        self.gaps=[]
        self.below=0.
        self.gap_comparisons=[]
        self.stop_streak=0.
        self.stops=0
        self.stop_line_served=False
        self.stop_line_crossed=False
        self.seen_motion=False
        self.marker_truth=None
        self.first_frame=None
        self.terminal_at=None
        self.initial_wall=time.monotonic()
        self.last_truth={}
        self.paths={k:np.asarray(v) for k,v in self.truth["lanes"].items()}
        self.create_subscription(ModelStates,"/truth/model_states",self.model_state,2)
        self.create_subscription(String,OBSERVATIONS_TOPIC,self.observation,10)
        self.create_subscription(String,STATUS_TOPIC,self.decision,10)
        self.video = None
        self.raw_video = None
        if self.record:
            self.create_subscription(CompressedImage,CAMERA_TOPIC,self.image,4)
            fourcc=cv2.VideoWriter_fourcc(*"mp4v")
            self.video=cv2.VideoWriter(str(self.run/"driver.mp4"),fourcc,12,(960,540))
            self.raw_video=cv2.VideoWriter(str(self.run/"rgb.mp4"),fourcc,12,(960,540))
            if not self.video.isOpened() or not self.raw_video.isOpened():
                raise RuntimeError("OpenCV could not open the MP4 recorders.")
            self.frame_index=0
        self.create_timer(.2,self.finish_if_needed,clock=Clock(clock_type=ClockType.STEADY_TIME))

    def observation(self,msg):
        data=json.loads(msg.data)
        self.observations[data["stamp"]]=data
        while len(self.observations)>25:
            self.observations.popitem(last=False)

    def image(self,msg):
        self.images[stamp(msg)]=bytes(msg.data)
        while len(self.images)>30:
            self.images.popitem(last=False)

    def decision(self,msg):
        status=json.loads(msg.data)
        t=status["stamp"]
        self.first_frame=t if self.first_frame is None else self.first_frame
        data=self.observations.get(t)
        self.last=status
        if status["terminal"] and self.terminal_at is None:
            self.terminal_at=t
        if data is None:
            return
        self.frames.append({k:status[k] for k in ("stamp","camera_command_sim_ms",
                                                "after_image_receive_ms","route","gap")})
        self.frames[-1]["traffic_ms"]=data["traffic_ms"]
        index=None
        if self.video and t in self.images:
            frame=cv2.imdecode(np.frombuffer(self.images[t],np.uint8),cv2.IMREAD_COLOR)
            if frame is not None:
                self.raw_video.write(frame)
                overlay=frame.copy()
                crop=annotate(overlay,data,status)
                if crop:
                    x,y,r,b=crop
                    overlay[385:525,805:945] = cv2.resize(frame[y:b,x:r],(140,140))
                    cv2.rectangle(overlay,(805,385),(945,525),(36,217,254),2)
                self.video.write(overlay)
                index=self.frame_index
                self.frame_index+=1
        self.evidence.write(json.dumps(dict(data=data,status=status,truth=self.last_truth,
                                            video_frame=index),separators=(",",":"))+"\n")

    def model_state(self,msg):
        t=self.get_clock().now().nanoseconds/1e9
        selected={"ego","lead_vehicle","north_blockage","west_blockage"}
        obs={name:[pose.position.x,pose.position.y,angle(pose.orientation)]
             for name,pose in zip(msg.name,msg.pose) if name in selected}
        if "ego" not in obs:
            return
        pose=np.array(obs["ego"])
        pos=pose[:2]
        self.last_truth=obs
        truth_routes=[np.vstack((self.paths["entry"],self.paths[k],self.paths["arrival"]))
                      for k in ("direct","diversion")]
        err=min(nearest(path,pos)[0] for path in truth_routes)
        lead=None
        for name,other in obs.items():
            if name=="ego":
                continue
            # The hatchback's SDF origin is 0.34 m behind its footprint centre.
            other_forward=np.array([math.cos(other[2]),math.sin(other[2])])
            shifted=[*(np.array(other[:2])+.34355*other_forward),other[2]]
            if rects_overlap(pose,shifted):
                self.collisions.add(name)
            forward=np.array([math.cos(pose[2]),math.sin(pose[2])])
            delta=np.array(other[:2])-pos
            along=float(delta@forward)
            lateral=abs(float(np.cross(forward,delta)))
            same_dir=abs(math.atan2(math.sin(other[2]-pose[2]),math.cos(other[2]-pose[2])))<.55
            if 0<along<27 and lateral<1.4 and same_dir:
                distance=along-(2.27+1.657)
                lead=distance if lead is None else min(lead,distance)
        velocity=0.
        if self.first_frame is not None and self.previous is not None:
            last_t,last_pos=self.previous
            dt=t-last_t
            if .012<dt<.4:
                velocity=float(np.linalg.norm(pos-last_pos)/dt)
                self.seen_motion|=velocity>.5
                if err>1.45 and not self.departing:
                    self.departures+=1
                    self.departing=True
                if err<1.17:
                    self.departing=False
                if self.seen_motion and velocity<.15:
                    self.stop_streak+=dt
                    if 0.8<=self.stop_streak<0.8+dt:
                        self.stops+=1
                    line=self.truth["line_y"]
                    if line-1.12<pos[1]+2.27<line+.28 and self.stop_streak>.75:
                        self.stop_line_served=True
                else:
                    self.stop_streak=0.
                if abs(pos[0]+16.93)<1.25 and pos[1]+2.27>=self.truth["line_y"]:
                    self.stop_line_crossed=True
                if lead is not None:
                    self.gaps.append(lead)
                    if lead<self.config["standstill_gap"]+velocity*self.config["following_time"]:
                        self.below+=dt
                    if self.last and self.last["gap"] is not None and abs(t-self.last["stamp"])<.28:
                        self.gap_comparisons.append(self.last["gap"]-lead)
        self.previous=t,pos
        if self.first_frame is not None:
            self.trajectory.write(json.dumps(dict(stamp=t,pose=pose.tolist(),speed=velocity,
                      departure_error=err,actual_gap=lead,overlaps=sorted(self.collisions)))+"\n")

    def finish_if_needed(self):
        t=self.get_clock().now().nanoseconds/1e9
        if (self.terminal_at is not None and t-self.terminal_at>1.5
                or time.monotonic()-self.initial_wall>self.maximum):
            self.finish()

    def finish(self):
        if self.finished:
            return
        self.finished=True
        truth=self.truth
        goal=truth["goal"]
        ego=self.last_truth.get("ego",[1e8,1e8])
        goal_distance=float(np.linalg.norm(np.array(ego[:2])-[goal["x"],goal["y"]]))
        last=self.last or {}
        reported=last.get("terminal")
        settled=self.stop_streak>.65
        arrival=reported=="arrived" and goal_distance<=goal["radius"] and settled
        controlled_stop=reported in ("blocked","blocked_late") and settled and not self.collisions
        sign=last.get("sign")
        expect="stop" if truth["signs"][0][1]=="14" else "priority"
        false_action=int(sign is not None and sign["action"]!=expect)
        missed=int(sign is None or sign["action"]!=expect)
        def quant(data,p):
            return None if not len(data) else float(np.percentile(data,p))
        result=dict(scenario=truth["scenario"],seed=truth["seed"],method=self.method,frames=len(self.frames),
                    duration_sim_s=(last["stamp"]-self.first_frame if last else None),
                    goal=arrival,controlled_stop=controlled_stop,reported=reported,settled=settled,
                    goal_distance_m=goal_distance,final_pose=ego,
                    decision_opportunities=1,expected_sign_action=expect,committed_sign=sign,
                    wrong_sign_action=false_action,missed_applicable=missed,
                    stop_line_served=self.stop_line_served,stop_line_crossed=self.stop_line_crossed,
                    sign_execution_error=int(expect=="stop" and self.stop_line_crossed and
                                             not self.stop_line_served),
                    unnecessary_stop=int(expect=="priority" and self.stop_line_served),
                    total_stops=self.stops,collisions=len(self.collisions),collision_actors=sorted(self.collisions),
                    departure_events=self.departures,min_gap_m=min(self.gaps,default=None),
                    seconds_below_following_gap=self.below,range_pairs=len(self.gap_comparisons),
                    range_bias_m=quant(self.gap_comparisons,50),
                    range_mae_m=(float(np.mean(np.abs(self.gap_comparisons)))
                                 if self.gap_comparisons else None),
                    route=last.get("route"),detour_success=arrival and last.get("route")=="diversion",
                    last_reason=last.get("reason"))
        for key in ("camera_command_sim_ms","after_image_receive_ms","traffic_ms"):
            values=[f[key] for f in self.frames]
            result[key]={"p50":quant(values,50),"p95":quant(values,95)}
        (self.run/"result.json").write_text(json.dumps(result,indent=2)+"\n")
        if self.video:
            self.video.release()
            self.raw_video.release()
        self.evidence.close()
        self.trajectory.close()
        self.get_logger().info(f"Run scored: {self.run/'result.json'}")


class TrafficActor(Node):
    def __init__(self):
        super().__init__("leftdrive_traffic_actor")
        run=Path(self.declare_parameter("output","").value)
        self.spec=json.loads((run/"truth.json").read_text())["actor"]
        self.first=None
        self.pending=None
        if self.spec:
            self.client=self.create_client(SetEntityState,"/truth/set_entity_state")
            self.create_subscription(String,OBSERVATIONS_TOPIC,self.start,1)
            self.create_timer(.08,self.move)

    def start(self,msg):
        if self.first is None:
            self.first=json.loads(msg.data)["stamp"]

    def move(self):
        if (self.first is None or not self.client.service_is_ready()
                or (self.pending is not None and not self.pending.done())):
            return
        elapsed=self.get_clock().now().nanoseconds/1e9-self.first
        spec=self.spec
        msg=SetEntityState.Request()
        msg.state.name="lead_vehicle"
        msg.state.reference_frame="world"
        p=msg.state.pose.position
        forward=spec["velocity"]*max(0.,elapsed-spec["wait"])
        p.x,p.y,p.z=spec["x"],min(spec["cap"],spec["start"]+forward),5.01
        yaw=math.pi/2
        if spec["pull_off"] and forward>5.3:
            u=min(1.,(forward-5.3)/6.)
            p.x-=4.2*(3*u*u-2*u*u*u)
            p.y=spec["start"]+5.3+4.2*u
            yaw+=math.atan(6*u*(1-u))
        msg.state.pose.orientation.z=math.sin(yaw/2)
        msg.state.pose.orientation.w=math.cos(yaw/2)
        self.pending=self.client.call_async(msg)


def main():
    rclpy.init()
    node=Score()
    try:
        while rclpy.ok() and not node.finished:
            rclpy.spin_once(node,timeout_sec=.25)
    except (KeyboardInterrupt,rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.finish()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def actor_main():
    from .nodes import spin
    spin(TrafficActor)
