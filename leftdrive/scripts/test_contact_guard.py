#!/usr/bin/env python3
"""Force a forward command into a parked car in a private Classic test world."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

import rclpy
from ament_index_python.packages import get_package_prefix
from gazebo_msgs.msg import ModelStates
from geometry_msgs.msg import Twist
from std_msgs.msg import String

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src/leftdrive_ros"))
from leftdrive_ros.scenario import add_car, put, vehicle


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args()
    out=args.output.resolve()
    out.parent.mkdir(parents=True,exist_ok=True)
    world_file=out.with_suffix(".world")
    tree=ET.Element("sdf",{"version":"1.6"})
    world=put(tree,"world",name="default")
    state=put(world,"plugin",name="evaluation_state",filename="libgazebo_ros_state.so")
    put(put(state,"ros"),"namespace","/truth")
    put(state,"update_rate",30)
    vehicle(world,(0.,0.,5.025,0.,0.,0.),Path(get_package_prefix("gazebo_plugins")))
    world.find("model/link[@name='chassis']").remove(world.find("model/link[@name='chassis']/sensor"))
    add_car(world,"traffic_parked_probe",8.,0.,0.)
    ET.ElementTree(tree).write(world_file)
    env=os.environ.copy()
    env.update(ROS_DOMAIN_ID="97",GAZEBO_MASTER_URI="http://127.0.0.1:11547",
               GAZEBO_MODEL_PATH=str(ROOT/"assets/gazebo_models"),GAZEBO_MODEL_DATABASE_URI="",
               GAZEBO_PLUGIN_PATH=str(Path(get_package_prefix("leftdrive_actuation"))/"lib")+":"+
               env.get("GAZEBO_PLUGIN_PATH",""))
    os.environ["ROS_DOMAIN_ID"]=env["ROS_DOMAIN_ID"]
    rclpy.init()
    node=rclpy.create_node("guard_probe")
    ego=[]
    events=[]
    def observe(msg):
        if "ego" in msg.name:
            ego.append(msg.pose[msg.name.index("ego")].position.x)
    node.create_subscription(ModelStates,"/truth/model_states",observe,10)
    node.create_subscription(String,"/leftdrive/contact_guard",lambda msg:events.append(msg.data),10)
    pub=node.create_publisher(Twist,"/leftdrive/cmd_vel",1)
    with out.with_suffix(".log").open("w") as log:
        server=subprocess.Popen(["gzserver",str(world_file),"-s","libgazebo_ros_init.so"],
                                env=env,stdout=log,stderr=subprocess.STDOUT)
        try:
            until=time.monotonic()+20
            while not ego and time.monotonic()<until:
                rclpy.spin_once(node,timeout_sec=.1)
            if not ego:
                raise RuntimeError("Simulator did not publish the test pose.")
            cmd=Twist()
            cmd.linear.x=3.
            until=time.monotonic()+6.
            while time.monotonic()<until:
                pub.publish(cmd)
                rclpy.spin_once(node,timeout_sec=.07)
            pub.publish(Twist())
            valid=bool(events) and 3.5<max(ego)<4.16
            record=dict(forced_command_mps=3.0,parked_actor_x_m=8.0,event_names=events,
                        farthest_ego_origin_x_m=max(ego),passed=valid)
            out.write_text(json.dumps(record,indent=2)+"\n")
            print(json.dumps(record))
            if not valid:
                raise RuntimeError("Contact rejection or travel envelope failed.")
        finally:
            node.destroy_node()
            rclpy.shutdown()
            if server.poll() is None:
                server.send_signal(signal.SIGINT)
                try:
                    server.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()


if __name__=="__main__":
    main()
