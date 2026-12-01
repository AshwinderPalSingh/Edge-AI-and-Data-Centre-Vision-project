#!/usr/bin/env python3
"""Render paired Gazebo RGB observations for the camera clearance experiment."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import time
from xml.etree import ElementTree as ET

import cv2
import numpy as np
import rclpy
from ament_index_python.packages import get_package_prefix
from gazebo_msgs.srv import SetEntityState
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage

from leftdrive_ros.city_map import RoadMap, left
from leftdrive_ros.city_scenario import build_city
from leftdrive_ros.nodes import CAMERA_TOPIC, decode, stamp
from leftdrive_ros.scenario import GROUND, add_car, put


ROOT = Path(__file__).resolve().parents[1]
# Whole streets are reserved for calibration and test before rendering.
STREETS = {
    "fit": (("B1", "C1"), ("D0", "C0"), ("A0", "A1")),
    "calibrate": (("B2", "C2"), ("D4", "C4")),
    "test": (("C3", "D3"), ("C1", "D1"), ("C4", "C3")),
}
REPLICATION_STREETS = {"test": (("B0", "C0"), ("B3", "C3"), ("D2", "C2"),
                               ("A3", "A4"), ("D0", "D1"), ("B4", "B3"))}
RANGES = tuple(range(10, 75, 2))
HIDDEN = np.array([-135., -125.])


class CameraCapture(Node):
    def __init__(self, server):
        super().__init__("clearance_capture")
        self.server = server
        self.frame = None
        self.client = self.create_client(SetEntityState, "/truth/set_entity_state")
        latest = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(CompressedImage, CAMERA_TOPIC, self.image, latest)

    def image(self, frame):
        self.frame = frame

    def wait(self, condition, timeout=30.):
        deadline = time.monotonic() + timeout
        while not condition():
            if self.server.poll() is not None:
                raise RuntimeError("Gazebo exited. See gazebo.log in the capture directory.")
            if time.monotonic() > deadline:
                raise TimeoutError("Gazebo did not provide the requested state or RGB frame.")
            rclpy.spin_once(self, timeout_sec=.05)

    def move(self, name, xy, yaw, z=GROUND, pitch=0.):
        request = SetEntityState.Request()
        request.state.name = name
        request.state.reference_frame = "world"
        pose = request.state.pose
        pose.position.x, pose.position.y = map(float, xy)
        pose.position.z = float(z)
        s, c = math.sin(yaw / 2), math.cos(yaw / 2)
        p, q = math.sin(pitch / 2), math.cos(pitch / 2)
        pose.orientation.x, pose.orientation.y = -s * p, c * p
        pose.orientation.z, pose.orientation.w = s * q, c * q
        pending = self.client.call_async(request)
        self.wait(pending.done)
        if not pending.result().success:
            raise RuntimeError(f"Gazebo could not position {name}")

    def capture(self, path):
        previous = stamp(self.frame)
        # Model transforms are applied asynchronously by the rendering thread.
        deadline = time.monotonic() + .30
        self.wait(lambda: stamp(self.frame) >= previous + .42 and time.monotonic() >= deadline)
        if not cv2.imwrite(str(path), decode(self.frame), [cv2.IMWRITE_PNG_COMPRESSION, 1]):
            raise RuntimeError(f"Couldn't save {path}")


def world(output):
    prefix = Path(get_package_prefix("gazebo_plugins"))
    manifest = build_city(ROOT, output, "city_static_pass", 0, prefix, "market-entry", "manual")
    path = output / "mission.world"
    tree = ET.parse(path)
    scene = tree.find("world")
    ego = scene.find("model[@name='ego']")
    ego.remove(ego.find("plugin[@name='ackermann']"))
    for car in scene.findall("include"):
        if (car.findtext("name", "").startswith("traffic_") or
                car.findtext("uri", "") == "model://ocean"):
            scene.remove(car)
    for name, mesh in (("blocker", "suv"), ("target_a", "hatchback_red"), ("target_b", "suv")):
        add_car(scene, name, *HIDDEN, 0.)
        scene[-1].find("uri").text = f"model://{mesh}"
    put(scene.find("physics"), "max_contacts", 1)
    tree.write(path, encoding="utf-8", xml_declaration=True)
    env = os.environ.copy()
    env.update(GAZEBO_MODEL_PATH=os.pathsep.join(manifest["models"] + ["/usr/share/gazebo-11/models"]),
               GAZEBO_RESOURCE_PATH=os.pathsep.join(map(str, (ROOT / "assets/citysim", "/usr/share/gazebo-11",
                    ROOT / "assets/gazebo_models/house_1/materials/textures"))),
               GAZEBO_MODEL_DATABASE_URI="")
    return path, env


def collect(output, port, quick, streets_by_split):
    path, env = world(output)
    env["GAZEBO_MASTER_URI"] = f"http://127.0.0.1:{port}"
    road = RoadMap(**json.loads((output / "city_map.json").read_text()))
    manifest = []
    with (output / "gazebo.log").open("w") as log, subprocess.Popen(
        ["gzserver", "--verbose", str(path), "-s", "libgazebo_ros_init.so"],
        env=env, stdout=log, stderr=subprocess.STDOUT,
    ) as server:
        rclpy.init()
        camera = CameraCapture(server)
        try:
            camera.wait(lambda: camera.frame is not None and camera.client.service_is_ready(), 90.)
            for split, streets in streets_by_split.items():
                for street_id, edge in enumerate(streets):
                    d = road.direction(*edge)
                    normal = left(d)
                    yaw = math.atan2(d[1], d[0])
                    for offset_id, blocker_offset in enumerate((.20, -1.15)):
                        name = f"{'-'.join(edge)}-{offset_id}"
                        folder = output / name
                        folder.mkdir()
                        rear = road.lane_point(*edge, 7.5 + (street_id % 2) * 1.4)
                        pitch = math.radians((0., -.5, .5)[street_id % 3])
                        camera.move("ego", rear + 1.45 * d, yaw, GROUND + .015, pitch)
                        blocker_x = 14. + (street_id % 3) * 2.
                        camera.move("blocker", rear + blocker_x * d + blocker_offset * normal, yaw)
                        target = "target_b" if (street_id + offset_id) % 2 else "target_a"
                        for actor in ("target_a", "target_b"):
                            camera.move(actor, HIDDEN, 0.)
                        camera.capture(folder / "empty.png")
                        centerline = -3.7
                        distances = (14, 22, 36, 50) if quick else RANGES
                        for distance in distances:
                            camera.move(target, rear + distance * d + centerline * normal, yaw + math.pi)
                            camera.capture(folder / f"{distance}.png")
                        manifest.append(dict(name=name, split=split, edge=edge, rear=rear.tolist(),
                                             yaw=yaw, pitch_offset=pitch, lateral=centerline,
                                             target=target, ranges=distances, blocker_x=blocker_x,
                                             edge_left=float((road.xy[edge[1]] - rear) @ d)))
                        temporary=output / "scenes.tmp"
                        temporary.write_text(json.dumps(manifest, indent=2) + "\n")
                        temporary.replace(output / "scenes.json")
                        print(f"Rendered {split} {name} ({len(distances) + 1} images)", flush=True)
                        if quick:
                            return
        finally:
            try:
                camera.destroy_node()
                if rclpy.ok():
                    rclpy.shutdown()
            finally:
                if server.poll() is None:
                    server.terminate()
                    try:
                        server.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        server.kill()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, default=11570)
    parser.add_argument("--quick", action="store_true", help="render one small smoke-test scene")
    parser.add_argument("--replication", action="store_true", help="render an independent set of test streets")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    collect(args.output.resolve(), args.port, args.quick, REPLICATION_STREETS if args.replication else STREETS)
