"""Build a run-specific SDF overlay and a private evaluator manifest."""
import argparse
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from .geometry import Camera

GROUND = 5.01
PAINT = 5.035
SCENARIOS = ("clear", "competing", "irrelevant_priority", "applicable_priority",
             "occluded", "slow", "queue", "detour", "blocked", "delivery")


def put(parent, tag, value=None, **attrs):
    child = ET.SubElement(parent, tag, attrs)
    if value is not None:
        child.text = str(value)
    return child


def pose(parent, *values):
    put(parent, "pose", " ".join(f"{v:.7f}" for v in values))


def box(link, name, center, size, color=None, yaw=0., collision=False):
    part = put(link, "collision" if collision else "visual", name=name)
    pose(part, *center, 0., 0., yaw)
    put(put(put(part, "geometry"), "box"), "size", " ".join(map(str, size)))
    if color:
        material = put(part, "material")
        put(material, "ambient", color)
        put(material, "diffuse", color)
    return part


def panel(link, name, center, normal, size, material_name, yaw=0., roll=0.):
    visual = put(link, "visual", name=name)
    pose(visual, *center, roll, 0., yaw)
    put(visual, "cast_shadows", "false")
    plane = put(put(visual, "geometry"), "plane")
    put(plane, "normal", normal)
    put(plane, "size", size)
    material = put(put(visual, "material"), "script")
    for kind in ("scripts", "textures"):
        put(material, "uri", f"model://scenario_art/materials/{kind}")
    put(material, "name", f"LeftDrive/{material_name}")


def static_link(world, name):
    model = put(world, "model", name=name)
    put(model, "static", "true")
    return put(model, "link", name="visuals")


def material_text(name):
    return f"""material LeftDrive/{name}
{{
    technique
    {{
        pass
        {{
            lighting off
            cull_hardware none
            cull_software none
            scene_blend alpha_blend
            alpha_rejection greater 128
            texture_unit
            {{
                texture {name}.png
                tex_address_mode clamp
                filtering trilinear
            }}
        }}
    }}
}}
"""


def sign_image(class_id):
    image = np.zeros((256, 256, 4), np.uint8)
    if class_id == "14":
        angles = np.deg2rad(np.arange(8) * 45 + 22.5)
        octagon = np.column_stack((128 + 133 * np.cos(angles), 128 + 133 * np.sin(angles)))
        cv2.fillConvexPoly(image, octagon.astype(np.int32), (245, 245, 245, 255), cv2.LINE_AA)
        cv2.fillConvexPoly(image, (128 + (octagon - 128) * .925).astype(np.int32),
                           (15, 25, 198, 255), cv2.LINE_AA)
        cv2.putText(image, "STOP", (24, 154), cv2.FONT_HERSHEY_DUPLEX, 2.27,
                    (250, 250, 250, 255), 5, cv2.LINE_AA)
    else:
        for radius, color in [(125, (25, 25, 25, 255)), (121, (248, 248, 248, 255)),
                              (95, (7, 182, 241, 255))]:
            poly = np.array([[128, 128-radius], [128+radius, 128],
                             [128, 128+radius], [128-radius, 128]])
            cv2.fillConvexPoly(image, poly, color, cv2.LINE_AA)
    return image


def round_path(points, radii):
    path = [np.array(points[0], float)]
    for i, radius in enumerate(radii, 1):
        a, b, c = np.array(points[i-1:i+2], float)
        incoming = (b-a) / np.linalg.norm(b-a)
        outgoing = (c-b) / np.linalg.norm(c-b)
        start, end = b - radius*incoming, b + radius*outgoing
        center = start + radius*outgoing
        for angle in np.linspace(0., math.pi/2, 28):
            path.append(center - radius*outgoing*math.cos(angle)
                        + radius*incoming*math.sin(angle))
        path[-1] = end
    path.append(np.array(points[-1], float))
    return np.array(path)


def sample(points, count=None, step=None):
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    x = np.linspace(0, arc[-1], count or math.ceil(arc[-1]/step)+1)
    return np.column_stack([np.interp(x, arc, points[:, i]) for i in range(2)])


def layout(seed):
    y = np.linspace(-43, -8.3, 110)
    s = (y - y[0]) / (y[-1] - y[0])
    amplitude = {0: .48, 1: -.42, 10: .81, 11: -.67, 12: .65}.get(seed, .55)
    x = -16.93 + amplitude * np.sin(2 * math.pi * s) * np.sin(math.pi*s)
    return {
        "entry": sample(np.column_stack([x, y]), count=20),
        "direct": sample(round_path([(-16.93, -6.6), (-16.93, 43.1),
                                     (-46.83, 43.1), (-46.83, 48.3)],
                                    [5.1, 5.0]), count=50),
        "diversion": sample(round_path([(-16.93, -7.35), (-16.93, -1.9),
                                        (-46.83, -1.9), (-46.83, 47.1)],
                                       [5.3, 5.35]), count=50),
        "arrival": sample(np.array([[-46.83, 48.8], [-46.83, 63.5]]), count=8),
    }


def road_paint(link, name, points, offset, dashed):
    line = sample(points, step=.62)
    for i, (a, b) in enumerate(zip(line, line[1:])):
        if dashed and i % 8 >= 4:
            continue
        delta = b - a
        direction = math.atan2(delta[1], delta[0])
        edge = (a + b) / 2 + offset * np.array([-math.sin(direction), math.cos(direction)])
        box(link, f"{name}_{i}", (*edge, PAINT), (np.linalg.norm(delta)+.012, .11, .015),
            "0.93 0.91 0.84 1", direction)


def add_car(world, name, x, y, yaw):
    inc = put(world, "include")
    put(inc, "name", name)
    put(inc, "uri", "model://hatchback_red")
    pose(inc, x, y, GROUND, 0., 0., yaw)


def vehicle(world, start, ros_prefix, max_speed=3.5, command_timeout_ms=550):
    model = ET.parse(ros_prefix / "share/gazebo_plugins/worlds/gazebo_ros_ackermann_drive_demo.world"
                     ).find("world/model")
    model.set("name", "ego")
    model.remove(model.find("pose"))
    pose(model, *start)
    put(model, "static", "true")
    for part in list(model):
        if part.tag in ("plugin", "joint"):
            model.remove(part)
    drive = put(model, "plugin", name="ackermann", filename="libleftdrive_ackermann.so")
    put(put(drive, "ros"), "namespace", "/leftdrive")
    put(drive, "max_speed", max_speed)
    put(drive, "command_timeout_ms", command_timeout_ms)
    chassis = model.find("link[@name='chassis']")
    c = Camera()
    sensor = put(chassis, "sensor", name="front", type="camera")
    pose(sensor, 0., -(c.forward-1.45), c.z, 0., c.pitch, -1.57)
    put(sensor, "always_on", "true")
    put(sensor, "update_rate", 12)
    camera = put(sensor, "camera")
    put(camera, "horizontal_fov", c.hfov)
    image = put(camera, "image")
    put(image, "width", c.width)
    put(image, "height", c.height)
    put(image, "format", "R8G8B8")
    clip = put(camera, "clip")
    put(clip, "near", .08)
    put(clip, "far", 100)
    plugin = put(sensor, "plugin", name="rgb", filename="libgazebo_ros_camera.so")
    put(put(plugin, "ros"), "namespace", "/leftdrive")
    put(plugin, "camera_name", "front")
    world.append(model)


def base_world(root, seed, bounds=(-70,24,-65,83)):
    base = root / "assets/citysim/worlds/simple_city.world"
    world_xml = ET.parse(base)
    world = world_xml.find("world")
    models = root / "assets/gazebo_models"
    city_models = root / "assets/citysim/models"
    for child in list(world):
        tag, name = child.tag, child.get("name", "")
        if tag in ("actor", "plugin") or (tag == "model" and "sidewalk" not in name):
            world.remove(child)
        elif tag == "include":
            asset = child.findtext("uri").split("://")[-1]
            x, y, *_ = map(float, child.findtext("pose", "0 0 0").split())
            if asset not in {"city_terrain", "ocean"} and (
                    not (models / asset / "model.config").is_file()
                    or asset in {"suv", "hatchback", "hatchback_red", "prius_hybrid", "construction_barrel"}
                    or not (bounds[0] < x < bounds[1] and bounds[2] < y < bounds[3])):
                world.remove(child)
    gui = world.find("gui")
    for plugin in gui.findall("plugin"):
        gui.remove(plugin)
    gui.find("camera/pose").text = "-31 -48 18 0 0.32 1.16"
    world.find("physics/max_step_size").text = "0.004"
    world.find("physics/real_time_update_rate").text = "250"
    light = world.find("light")
    light.find("cast_shadows").text = "false"
    illumination = {10: .73, 11: .89, 12: .62}.get(seed, .8)
    light.find("diffuse").text = f"{illumination} {illumination} {illumination} 1"
    for road in world.findall("road"):
        if road.find("material") is None:
            script = put(put(road, "material"), "script")
            put(script, "uri", "file://media/materials/scripts/gazebo.material")
            put(script, "name", "Gazebo/Road")
    state = put(world, "plugin", name="evaluation_state", filename="libgazebo_ros_state.so")
    put(put(state, "ros"), "namespace", "/truth")
    put(state, "update_rate", 20)

    return world_xml, world, models, city_models


def build(root, output, scenario, seed, ros_prefix):
    world_xml, world, models, city_models = base_world(root, seed)
    output.mkdir(parents=True, exist_ok=True)
    art = output / "models/scenario_art"
    textures = art / "materials/textures"
    scripts = art / "materials/scripts"
    textures.mkdir(parents=True, exist_ok=True)
    scripts.mkdir(parents=True, exist_ok=True)
    materials = []
    lanes = layout(seed)
    road = static_link(world, "left_hand_markings")
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_250)
    for (segment, points), first_id in zip(lanes.items(), (0, 20, 70, 120)):
        road_paint(road, segment+"_edge", points, 1.37, False)
        road_paint(road, segment+"_center", points, -1.46, True)
        for marker_id, (x, y) in enumerate(points, first_id):
            name = f"marker_{marker_id}"
            code = cv2.aruco.generateImageMarker(dictionary, marker_id, 144)
            code = cv2.copyMakeBorder(code, 24, 24, 24, 24, cv2.BORDER_CONSTANT, value=255)
            cv2.imwrite(str(textures / f"{name}.png"), code)
            materials.append(material_text(name))
            size = "1.33 2.0" if marker_id in (19,73,74) else "0.86 0.86"
            panel(road, name, (x, y, PAINT+.016), "0 0 1", size, name)

    line_y = -7.82
    box(road, "stop_line", (-16.93, line_y, PAINT+.016), (2.73, .20, .015),
        "0.98 0.97 0.92 1")
    sign_anchor = -11.1 + {10: 1.0, 11: -1.15, 12: .25}.get(seed, 0)
    applicable = "12" if scenario == "applicable_priority" else "14"
    irrelevant = "12" if scenario == "irrelevant_priority" or applicable == "14" else "14"
    signs = [("applicable", applicable, -18.96, sign_anchor, 0.)]
    # The applicable-state pair uses identical competing-sign locations and classes.
    if scenario in ("competing", "irrelevant_priority", "applicable_priority", "occluded"):
        irrelevant = "12" if scenario in ("irrelevant_priority", "occluded") else "14"
        if scenario == "competing":
            irrelevant = "14"
        signs.append(("other_approach", irrelevant, -21.05, -6.85 + .4*(seed % 3),
                      math.radians(38)))
    if scenario == "clear":
        signs = signs[:1]
    for class_id in ("12", "14"):
        name = f"sign_{class_id}"
        cv2.imwrite(str(textures / f"{name}.png"), sign_image(class_id))
        materials.append(material_text(name))
    for sign_name, class_id, x, y, yaw in signs:
        sign = static_link(world, sign_name)
        box(sign, "post", (x, y, GROUND+.87), (.075, .075, 1.74), "0.43 0.44 0.45 1")
        panel(sign, "face", (x+.055*math.sin(yaw), y-.055*math.cos(yaw), GROUND+1.80), "0 0 1", "1.14 1.14",
              f"sign_{class_id}", yaw, math.pi/2)
        if scenario == "occluded" and sign_name == "applicable":
            box(sign, "occluding_post", (x+.31, y-.40, GROUND+1.00), (.13,.14,2.0),
                "0.48 0.47 0.42 1")
    (scripts / "mission.material").write_text("".join(materials))
    actor = None
    if scenario in ("slow", "queue", "delivery"):
        actor = {"start": -23.4, "x": -16.93, "cap": 72.,
                 "velocity": 1.35, "wait": (11. + .3*(seed % 3) if scenario == "queue"
                                            else 8. if scenario == "delivery" else 0.),
                 "pull_off": scenario == "delivery"}
        add_car(world, "lead_vehicle", actor["x"], actor["start"], math.pi/2)
    if scenario in ("detour", "blocked", "delivery"):
        add_car(world, "north_blockage", -16.93, 2.05, math.pi/2+.10)
    if scenario == "blocked":
        add_car(world, "west_blockage", -24.95, -1.9, math.pi)
    shift = {0: 0., 1: .18, 10: -.27, 11: .22, 12: -.18}.get(seed, 0.)
    start = (-16.92+shift, -37.0 + .37*(seed % 3), GROUND+.015, 0., 0., math.pi/2+shift*.10)
    vehicle(world, start, ros_prefix)
    world_xml.write(output / "mission.world", encoding="utf-8", xml_declaration=True)
    manifest = dict(seed=seed, scenario=scenario, start=start,
                    lanes={k:v.tolist() for k,v in lanes.items()}, signs=signs, line_y=line_y,
                    goal={"name":"Parcel Bay", "x":-46.83, "y":57.9, "radius":2.5},
                    actor=actor, models=[str(art.parent), str(city_models), str(models)])
    (output / "truth.json").write_text(json.dumps(manifest, indent=2)+"\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ros-prefix", type=Path, default=Path("/opt/ros/humble"))
    parser.add_argument("--scenario", choices=SCENARIOS, default="clear")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    build(args.root.resolve(), args.output.resolve(), args.scenario, args.seed, args.ros_prefix)


if __name__ == "__main__":
    main()
