"""ROS nodes for the image-only side of the experiment."""
import json
from pathlib import Path
import time

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String

from .behavior import Driver, METHODS
from .vision import Vision

CAMERA_TOPIC = "/leftdrive/front/image_raw/compressed"
OBSERVATIONS_TOPIC = "/leftdrive/observations"
STATUS_TOPIC = "/leftdrive/decisions"
COMMAND_TOPIC = "/leftdrive/cmd_vel"


def decode(msg):
    return cv2.imdecode(np.frombuffer(msg.data,np.uint8),cv2.IMREAD_COLOR)


def stamp(msg):
    return msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9


def send_json(pub, data):
    pub.publish(String(data=json.dumps(data,separators=(",",":"),allow_nan=False)))


class Perception(Node):
    def __init__(self):
        super().__init__("leftdrive_perception")
        project = self.declare_parameter("project1", "").value
        weights = self.declare_parameter("weights", "").value
        self.vision = Vision(Path(project),Path(weights),self.declare_parameter("city",False).value,
                             self.declare_parameter("signals",False).value)
        self.publisher = self.create_publisher(String,OBSERVATIONS_TOPIC,1)
        self.camera = self.create_subscription(CompressedImage,CAMERA_TOPIC,self.receive,1)
        self.first = True
        self.last_capture = -1.

    def receive(self, msg):
        captured = stamp(msg)
        if captured<=self.last_capture:
            return
        self.last_capture=captured
        clock_seconds = self.get_clock().now().nanoseconds/1e9
        if clock_seconds-captured>.5:
            return
        received = time.monotonic_ns()
        frame = decode(msg)
        if frame is None or frame.shape[:2]!=(self.vision.camera.height,self.vision.camera.width):
            self.get_logger().warning("Camera frame is invalid or differs from configured intrinsics.",
                                      throttle_duration_sec=4.)
            return
        data = self.vision.process(frame)
        if self.first:
            self.get_logger().info(f"First timestamped RGB frame {captured:.3f}")
            self.first=False
        data.update(stamp=captured,received_ns=received)
        send_json(self.publisher,data)


class Control(Node):
    def __init__(self):
        super().__init__("leftdrive_driver")
        config = Path(self.declare_parameter("config","").value)
        meta = Path(self.declare_parameter("class_metadata","").value)
        method = self.declare_parameter("method","geometry").value
        if method not in METHODS:
            raise ValueError(f"Expected a sign method in {METHODS}")
        classes=json.loads(meta.read_text())["classes"]
        city_map=self.declare_parameter("city_map","").value
        self.maximum_observation_age=.75 if city_map else .47
        self.maximum_command_age=.96 if city_map else .72
        if city_map:
            from .city_driver import CityDriver
            from .city_map import RoadMap
            from .clearance import Detectability
            road=RoadMap(**json.loads(Path(city_map).read_text()))
            destination=self.declare_parameter("destination","northeast").value
            rule_mode=self.declare_parameter("rule_mode","consensus").value
            clearance_mode=self.declare_parameter("clearance_mode","shadow").value
            model_path=self.declare_parameter("clearance_model","").value
            oncoming_speed=self.declare_parameter("clearance_oncoming_speed",4.6).value
            if clearance_mode not in ("legacy", "shadow", "gate") or not 0.<oncoming_speed<=20.:
                raise ValueError("Invalid clearance mode or oncoming speed")
            model=Detectability.load(model_path) if model_path and clearance_mode!="legacy" else None
            if clearance_mode=="gate" and model is None:
                raise ValueError("Gate mode requires a fitted clearance model")
            self.driver=CityDriver(road,destination,classes,rule_mode,clearance_mode,model,oncoming_speed)
            self.goal=self.create_subscription(String,"/leftdrive/destination",self.new_goal,10)
            self.rviz_goal=self.create_subscription(PoseStamped,"/leftdrive/goal_pose",self.map_goal,10)
        else:
            self.driver = Driver(method,json.loads(config.read_text()),classes)
        self.messages = self.create_subscription(String,OBSERVATIONS_TOPIC,self.receive,1)
        self.command = self.create_publisher(Twist,COMMAND_TOPIC,1)
        self.status = self.create_publisher(String,STATUS_TOPIC,10)
        self.last_frame = None
        self.last_output = None
        self.last_reason = None
        self.goal_error = ""
        self.watchdog = self.create_timer(.10,self.watch,clock=Clock(clock_type=ClockType.STEADY_TIME))

    def new_goal(self,msg):
        self.request_goal(msg.data.strip().lower())

    def map_goal(self,msg):
        if msg.header.frame_id!="map":
            self.goal_error="Use the map fixed frame for RViz goals."
            self.get_logger().warning(self.goal_error)
            return
        point=msg.pose.position
        self.request_goal(f"{point.x:.3f},{point.y:.3f}")

    def request_goal(self, destination):
        if self.driver.set_destination(destination):
            self.goal_error=""
            self.get_logger().info(f"Added destination request {self.driver.destination}")
        else:
            self.goal_error=f"Goal {destination} is off the mapped lanes. Click a road."
            self.get_logger().warning(self.goal_error)

    def act(self,speed,steer):
        msg=Twist()
        msg.linear.x=float(speed)
        msg.angular.z=float(steer)
        self.command.publish(msg)

    def receive(self,msg):
        observed=json.loads(msg.data)
        current=self.get_clock().now().nanoseconds/1e9
        observation_age=current-observed["stamp"]
        if observation_age>self.maximum_observation_age or (self.driver.stamp is not None
                                            and observed["stamp"]<=self.driver.stamp):
            return
        self.last_frame=time.monotonic()
        observed["observation_age"]=observation_age
        output=self.driver.update(observed)
        self.last_output=output
        self.act(*output["command"])
        if output["reason"]!=self.last_reason:
            self.get_logger().info(output["reason"])
            self.last_reason=output["reason"]
        output.update(stamp=observed["stamp"],
                      camera_command_sim_ms=1e3*(current-observed["stamp"]),
                      after_image_receive_ms=(time.monotonic_ns()-observed["received_ns"])/1e6)
        if self.goal_error:
            output["goal_error"]=self.goal_error
        send_json(self.status,output)

    def watch(self):
        if self.last_frame is None or time.monotonic()-self.last_frame>self.maximum_command_age:
            self.act(0.,0.)
            self.driver.command=(0.,0.)
            if self.last_reason!="camera or inference watchdog":
                self.last_reason="camera or inference watchdog"
                self.get_logger().warning(self.last_reason)

    def destroy_node(self):
        if rclpy.ok():
            self.act(0.,0.)
        return super().destroy_node()


def spin(cls):
    rclpy.init()
    node=cls()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt,rclpy.executors.ExternalShutdownException):
        pass
    except RuntimeError:
        if rclpy.ok():
            raise
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def perception_main():
    spin(Perception)


def driver_main():
    spin(Control)
