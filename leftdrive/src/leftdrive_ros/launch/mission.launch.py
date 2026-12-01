import errno
import socket
from pathlib import Path
import os
from urllib.parse import urlsplit

from ament_index_python.packages import get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, ExecuteProcess, OpaqueFunction, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from leftdrive_ros.behavior import METHODS
from leftdrive_ros.scenario import SCENARIOS, build
from leftdrive_ros.city_scenario import SCENARIOS as CITY_SCENARIOS, build_city


def check_gazebo_port(master):
    port=urlsplit(master).port or 11345
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        try:
            probe.bind(("0.0.0.0",port))
        except OSError as error:
            if error.errno!=errno.EADDRINUSE:
                raise
            raise RuntimeError(
                f"Gazebo port {port} is already in use. If LeftDrive is open, use its RViz window "
                "or close RViz before launching again."
            ) from None


def assemble(context):
    def value(name):
        return LaunchConfiguration(name).perform(context)
    master=value("master")
    check_gazebo_port(master)
    root=Path(value("root")).expanduser().resolve()
    project=root.parent/"project1_classification"
    output=Path(value("output")).expanduser().resolve()
    if (output/"result.json").exists():
        raise ValueError(f"Output already contains a scored run: {output}")
    config=Path(get_package_share_directory("leftdrive_ros"))/"config/mission.json"
    scenario=value("scenario")
    ros_prefix=Path(get_package_prefix("gazebo_plugins"))
    city=scenario in CITY_SCENARIOS
    rviz=value("rviz")=="true"
    if rviz and not city:
        raise ValueError("The RViz goal interface requires a city scenario.")
    if city and value("destination")=="manual" and value("batch")=="true":
        raise ValueError("Use batch:=false to select goals interactively.")
    clearance_model=value("clearance_model")
    if city and not clearance_model:
        fitted=root/"evidence/vision_clearance_model.json"
        if fitted.is_file():
            clearance_model=str(fitted)
    if city and value("clearance_mode")=="gate" and not clearance_model:
        raise ValueError("Gate mode requires clearance_model:=/path/to/fitted-model.json")
    if city:
        manifest=build_city(root,output,scenario,int(value("seed")),ros_prefix,
                            value("start"),value("destination"))
    else:
        manifest=build(root,output,scenario,int(value("seed")),ros_prefix)
    env={
        "GAZEBO_MODEL_PATH":os.pathsep.join(manifest["models"]+["/usr/share/gazebo-11/models"]),
        "GAZEBO_RESOURCE_PATH":os.pathsep.join([
            str(root/"assets/citysim"),"/usr/share/gazebo-11",
            str(root/"assets/gazebo_models/house_1/materials/textures"),
        ]),
        "GAZEBO_PLUGIN_PATH":os.pathsep.join([str(Path(get_package_prefix("leftdrive_actuation"))/"lib"),
                                              os.environ.get("GAZEBO_PLUGIN_PATH","")]),
        "GAZEBO_MODEL_DATABASE_URI":"",
        "GAZEBO_MASTER_URI":master,
    }
    server=ExecuteProcess(cmd=["gzserver","--verbose",str(output/"mission.world"),
                               "-s","libgazebo_ros_init.so","-s","libgazebo_ros_factory.so"],
                          additional_env=env,output="log")
    options={"package":"leftdrive_ros","output":"screen"}
    sim={"use_sim_time":True}
    perception=Node(executable="perception",**options,parameters=[sim,{
        "project1":str(project),"weights":str(root/"assets/yolov8n.pt"),"city":city,
        "signals":bool(manifest.get("signals"))}])
    driver=Node(executable="driver",**options,parameters=[sim,{"config":str(config),
        "class_metadata":str(project/"outputs/classifier_meta.json"),"method":value("method"),
        "city_map":str(output/"city_map.json") if city else "",
        "destination":value("destination"),"rule_mode":value("rule_mode"),
        "clearance_mode":value("clearance_mode"),"clearance_model":clearance_model,
        "clearance_oncoming_speed":float(value("clearance_oncoming_speed"))}])
    batch=value("batch")=="true"
    evaluation={"output":str(output),
        "record":value("record")=="true","timeout":float(value("timeout")),
        "config":str(config),"method":value("method")}
    if city:
        evaluation["stop_on_terminal"]=batch
    scorer=Node(executable="city_score" if city else "evaluator",**options,parameters=[sim,evaluation])
    shutdown=RegisterEventHandler(OnProcessExit(target_action=scorer,on_exit=[
        EmitEvent(event=Shutdown(reason="Evaluator ended the batch run"))]))
    dead_server=RegisterEventHandler(OnProcessExit(target_action=server,on_exit=[
        EmitEvent(event=Shutdown(reason="Gazebo server exited"))]))
    actions=[dead_server,server,perception,driver]
    if batch:
        actions.append(shutdown)
    actions.append(scorer)
    if not city and manifest["actor"]:
        actions.append(Node(executable="actor",**options,parameters=[sim,{"output":str(output)}]))
    if rviz or value("gui")=="true":
        gui_env=os.environ.copy()
        # OpenCV's bundled Qt plugins are incompatible with Gazebo's system Qt.
        for key in ("QT_QPA_PLATFORM_PLUGIN_PATH","QT_QPA_FONTDIR"):
            if "/cv2/" in gui_env.get(key,""):
                gui_env.pop(key)
        gui_env.update(env,QT_QPA_PLATFORM="xcb",QT_QPA_PLATFORMTHEME="generic",
                       QT_STYLE_OVERRIDE="Fusion",XDG_CURRENT_DESKTOP="Gazebo")
        if value("gui")=="true":
            actions.append(ExecuteProcess(cmd=["gzclient"],env=gui_env,output="screen"))
        if rviz:
            actions.append(Node(executable="city_view",**options,parameters=[sim,{"map":str(output/"city_map.json")}]))
            view_config=str(config.with_name("city.rviz"))
            rviz_node=Node(package="rviz2",executable="rviz2",arguments=["-d",view_config],
                           parameters=[sim],env=gui_env,output="screen")
            if not batch:
                actions.append(RegisterEventHandler(OnProcessExit(target_action=rviz_node,on_exit=[
                    EmitEvent(event=Shutdown(reason="RViz closed"))])))
            actions.append(rviz_node)
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("root",default_value=str(Path.cwd())),
        DeclareLaunchArgument("output",default_value=str(Path.cwd()/"runs/demo")),
        DeclareLaunchArgument("scenario",default_value="clear",choices=SCENARIOS+CITY_SCENARIOS),
        DeclareLaunchArgument("start",default_value="depot"),
        DeclareLaunchArgument("destination",default_value="northeast"),
        DeclareLaunchArgument("rule_mode",default_value="consensus",choices=("consensus","top1")),
        DeclareLaunchArgument("clearance_mode",default_value="shadow",choices=("legacy","shadow","gate")),
        DeclareLaunchArgument("clearance_model",default_value=""),
        DeclareLaunchArgument("clearance_oncoming_speed",default_value="4.6"),
        DeclareLaunchArgument("method",default_value="geometry",choices=METHODS),
        DeclareLaunchArgument("seed",default_value="0"),
        DeclareLaunchArgument("timeout",default_value="165."),
        DeclareLaunchArgument("gui",default_value="false",choices=("false","true")),
        DeclareLaunchArgument("rviz",default_value="false",choices=("false","true")),
        DeclareLaunchArgument("record",default_value="true",choices=("false","true")),
        DeclareLaunchArgument("batch",default_value="true",choices=("false","true")),
        DeclareLaunchArgument("master",default_value=os.environ.get("GAZEBO_MASTER_URI",
                                                                  "http://127.0.0.1:11345")),
        OpaqueFunction(function=assemble),
    ])
