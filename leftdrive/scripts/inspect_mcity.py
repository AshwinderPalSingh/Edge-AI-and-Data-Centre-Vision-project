#!/usr/bin/env python3
"""Take a driver-height snapshot of the pinned OSRF Mcity candidate."""
import argparse
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import rclpy
from sensor_msgs.msg import CompressedImage

REVISION="38a4686dd573739dcd237187030efba3ce4913b0"
SENSOR="""<model name="inspection_cam"><static>true</static>
  <pose>89.90 -309.03 1.72 0 0.23 1.63</pose>
  <link name="base"><sensor name="view" type="camera"><always_on>true</always_on>
    <update_rate>4</update_rate>
    <camera><horizontal_fov>1.65</horizontal_fov>
      <image><width>960</width><height>540</height><format>R8G8B8</format></image>
      <clip><near>.08</near><far>150</far></clip></camera>
    <plugin name="inspection_camera" filename="libgazebo_ros_camera.so">
      <ros><namespace>/world_inspection</namespace></ros><camera_name>forward</camera_name>
    </plugin>
  </sensor></link></model>"""


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkout",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--pose",nargs=4,type=float,metavar=("X","Y","Z","YAW"),
                   default=(89.90,-309.03,1.72,1.63))
    args=p.parse_args()
    base=args.checkout.resolve()
    if subprocess.check_output(["git","-C",base,"rev-parse","HEAD"],text=True).strip()!=REVISION:
        p.error(f"Use the Mcity checkout at {REVISION}.")
    path=base/"car_demo"
    tree=ET.parse(path/"worlds/mcity.world")
    world=tree.find("world")
    for element in list(world):
        if element.tag in {"state","plugin","actor","include","gui"} or (
                element.tag=="model" and element.get("name") not in {"cafe","Gas Station"}):
            world.remove(element)
    sensor=ET.fromstring(SENSOR)
    x,y,z,yaw=args.pose
    sensor.find("pose").text=f"{x} {y} {z} 0 0.23 {yaw}"
    world.append(sensor)
    os.environ["ROS_DOMAIN_ID"]="59"
    os.environ["GAZEBO_MASTER_URI"]="http://127.0.0.1:11465"
    os.environ["GAZEBO_MODEL_PATH"]=str(path/"models")
    os.environ["GAZEBO_MODEL_DATABASE_URI"]=""
    args.output.parent.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(2)
    with tempfile.TemporaryDirectory() as folder, args.output.with_suffix(".log").open("w") as log:
        world_file=Path(folder)/"mcity.world"
        tree.write(world_file)
        machine=subprocess.Popen(["gzserver","--verbose",str(world_file),"-s","libgazebo_ros_init.so"],
                                 stdout=log,stderr=subprocess.STDOUT)
        rclpy.init()
        node=rclpy.create_node("world_inspection")
        captured=[]
        node.create_subscription(CompressedImage,"/world_inspection/forward/image_raw/compressed",
                                 captured.append,1)
        try:
            t=time.monotonic()
            while len(captured)<6 and time.monotonic()-t<35 and machine.poll() is None:
                rclpy.spin_once(node,timeout_sec=.25)
            if not captured:
                raise RuntimeError(f"No Mcity camera images. See {args.output.with_suffix('.log')}")
            data=cv2.imdecode(np.frombuffer(captured[-1].data,np.uint8),cv2.IMREAD_COLOR)
            cv2.imwrite(str(args.output),data)
        finally:
            node.destroy_node()
            rclpy.shutdown()
            if machine.poll() is None:
                machine.send_signal(signal.SIGINT)
                try:
                    machine.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    machine.kill()
                    machine.wait()


if __name__=="__main__":
    main()
