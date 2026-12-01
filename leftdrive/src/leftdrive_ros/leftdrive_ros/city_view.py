"""RViz display of the static road map and the rover's camera-derived decisions."""
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np
from geometry_msgs.msg import Point, TransformStamped
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import String
from tf2_ros import StaticTransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray

from .city_map import RoadMap
from .evaluator import annotate
from .nodes import CAMERA_TOPIC, OBSERVATIONS_TOPIC, STATUS_TOPIC, decode, spin, stamp


def marker(kind, name, index, scale, color):
    msg=Marker()
    msg.header.frame_id="map"
    msg.ns,msg.id,msg.type=name,index,kind
    msg.pose.orientation.w=1.
    msg.scale.x,msg.scale.y,msg.scale.z=scale
    msg.color.r,msg.color.g,msg.color.b,msg.color.a=color
    return msg


def points(coordinates, height=.08):
    return [Point(x=float(x),y=float(y),z=height) for x,y in coordinates]


class CityView(Node):
    def __init__(self):
        super().__init__("leftdrive_city_view")
        cv2.setNumThreads(1)
        data=Path(self.declare_parameter("map","").value).read_text()
        self.road=RoadMap(**json.loads(data))
        self.frames={}
        self.observations={}
        self.state=None
        self.overlay_stamp=-1.
        self.preview_at=-math.inf
        self.route_key=None
        self.route=[]
        self.map_pub=self.create_publisher(MarkerArray,"/leftdrive/rviz/map",
            QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.path_pub=self.create_publisher(MarkerArray,"/leftdrive/rviz/plan",1)
        self.overlay=self.create_publisher(Image,"/leftdrive/rviz/driver_view",1)
        self.preview=self.create_publisher(Image,"/leftdrive/rviz/front_rgb",1)
        self.frame_broadcaster=StaticTransformBroadcaster(self)
        frame=TransformStamped()
        frame.header.frame_id="map"
        frame.child_frame_id="city_origin"
        frame.transform.rotation.w=1.
        self.frame_broadcaster.sendTransform(frame)
        self.create_subscription(CompressedImage,CAMERA_TOPIC,self.image,4)
        self.create_subscription(String,OBSERVATIONS_TOPIC,self.observe,4)
        self.create_subscription(String,STATUS_TOPIC,self.status,4)
        self.create_timer(.23,self.plan)
        self.publish_map()

    def publish_map(self):
        road=marker(Marker.LINE_LIST,"roadbed",0,(7.3,1.,1.),(.25,.29,.32,1.))
        lanes=marker(Marker.LINE_LIST,"lanes",0,(.18,1.,1.),(.60,.65,.68,1.))
        bay=marker(Marker.LINE_STRIP,"turnaround bay",0,(.45,1.,1.),(.71,.64,.39,.8))
        layers=[road,lanes]
        for a,b in self.road.edges:
            if a<b:
                road.points.extend(points([self.road.xy[a],self.road.xy[b]],.02))
            lanes.points.extend(points([self.road.lane_point(a,b,3.8),
                                        self.road.lane_point(a,b,self.road.length(a,b)-3.8)]))
        for key in self.road.turnarounds:
            bay.points=points(self.road.turnaround_path(tuple(key.split("-"))))
            layers.append(bay)
        if self.road.signals:
            fixtures=marker(Marker.SPHERE_LIST,"signal fixtures",0,(1.3,1.3,.6),(.65,.68,.70,.9))
            fixtures.points=points([head["head"] for head in self.road.signals.values()],.28)
            layers.append(fixtures)
        for index,name in enumerate(self.road.addresses):
            _,xy,_=self.road.address(name)
            label=marker(Marker.TEXT_VIEW_FACING,"addresses",index,(1.,1.,3.),(.88,.92,.96,1.))
            label.text=self.road.addresses[name]["name"]
            label.pose.position=points([xy],.20)[0]
            layers.append(label)
        self.map_pub.publish(MarkerArray(markers=layers))

    @staticmethod
    def remember(buffer, stamp_value, data):
        buffer[stamp_value]=data
        if len(buffer)>30:
            buffer.pop(next(iter(buffer)))

    def image(self,msg):
        self.remember(self.frames,stamp(msg),msg)
        now=time.monotonic()
        if now-self.preview_at>=.065 and self.preview.get_subscription_count():
            raw=decode(msg)
            if raw is not None:
                self.publish_image(self.preview,msg.header,raw)
                self.preview_at=now
        self.paint()

    def observe(self,msg):
        data=json.loads(msg.data)
        self.remember(self.observations,data["stamp"],data)
        self.paint()

    def status(self,msg):
        self.state=json.loads(msg.data)
        self.paint()

    def paint(self):
        if self.state is None:
            return
        t=self.state["stamp"]
        if t<=self.overlay_stamp:
            return
        original=self.frames.get(t)
        data=self.observations.get(t)
        if original is None or data is None:
            return
        raw=decode(original)
        if raw is None:
            return
        img=raw.copy()
        crop=annotate(img,data,self.state)
        if crop:
            x,y,right,bottom=crop
            img[387:525,807:945]=cv2.resize(raw[y:bottom,x:right],(138,138))
        self.publish_image(self.overlay,original.header,img,(800,450))
        self.overlay_stamp=t

    @staticmethod
    def publish_image(publisher,header,image,size=(640,360)):
        scaled=cv2.resize(image,size,interpolation=cv2.INTER_AREA)
        publisher.publish(Image(header=header,height=scaled.shape[0],width=scaled.shape[1],
                                encoding="bgr8",step=scaled.shape[1]*3,data=scaled.tobytes()))

    def plan(self):
        s=self.state
        if s is None:
            return
        layers=[]
        road_route, goal=s["route"],s["city_goal"]
        if (road_route,goal)!=self.route_key:
            self.route_key=(road_route,goal)
            self.route=[]
            if road_route and goal!="manual":
                _,destination,_=self.road.address(goal)
                self.route=points(self.road.route_path(road_route.split(" / "),destination)[::4],.15)
        route=marker(Marker.LINE_STRIP,"route",0,(.55,1.,1.),(.10,.72,1.,1.))
        route.points=self.route
        local=marker(Marker.LINE_STRIP,"local path",0,(.85,1.,1.),(.48,1.,.36,1.))
        local.points=points(s["local_path"],.20)
        closures=marker(Marker.LINE_LIST,"observed closures",0,(1.2,1.,1.),(1.,.28,.22,.9))
        for a,b in set(map(tuple,s["dynamic_closed_edges"]+s["sign_closed_edges"])):
            closures.points.extend(points([self.road.lane_point(a,b,4.5),
                            self.road.lane_point(a,b,self.road.length(a,b)-4.5)],.19))
        layers.extend([route,local,closures])
        light=s.get("traffic_signal")
        colors={"red":(1.,.20,.21,1.),"amber":(1.,.72,.19,1.),"green":(.25,1.,.45,1.)}
        light_marker=marker(Marker.SPHERE,"camera-read signal",0,(2.9,2.9,1.),
                            colors.get(light["phase"] if light else None,(.66,.72,.83,1.)))
        if light:
            head=self.road.signals["-".join(light["approach"])]["head"]
            light_marker.pose.position=points([head],.65)[0]
        else:
            light_marker.action=Marker.DELETE
        layers.append(light_marker)
        for kind,color in (("vehicle",(1.,.71,.24,1.)),("barrier",(1.,.25,.12,1.))):
            obstacles=marker(Marker.SPHERE_LIST,kind,0,(2.3,2.3,.8),color)
            obstacles.points=points([(t["x"],t["y"]) for t in s["obstacle_tracks"]
                                      if t["kind"]==kind],.40)
            layers.append(obstacles)
        target=marker(Marker.SPHERE,"goal",0,(3.6,3.6,1.),(.54,1.,.34,.9))
        if goal=="manual":
            target.action=Marker.DELETE
        else:
            target.pose.position=points([self.road.address(goal)[1]],.30)[0]
        layers.append(target)
        if s["city_pose"] is not None:
            x,y,heading=s["city_pose"]
            rover=marker(Marker.ARROW,"camera-localized rover",0,(4.9,2.0,.8),(.92,.93,1.,1.))
            rover.pose.position=Point(x=x,y=y,z=.45)
            rover.pose.orientation.z=math.sin(heading*.5)
            rover.pose.orientation.w=math.cos(heading*.5)
            layers.append(rover)
        for layer in layers:
            if layer.type in (Marker.LINE_STRIP,Marker.LINE_LIST,Marker.SPHERE_LIST) and not layer.points:
                layer.action=Marker.DELETE
        self.path_pub.publish(MarkerArray(markers=layers))


def main():
    spin(CityView)
