from glob import glob
from setuptools import setup

setup(
    name="leftdrive_ros",
    version="0.1.0",
    packages=["leftdrive_ros"],
    package_data={"leftdrive_ros": ["sign_faces/*.png", "sign_faces/SOURCES.md"]},
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/leftdrive_ros"]),
        ("share/leftdrive_ros", ["package.xml"]),
        ("share/leftdrive_ros/launch", glob("launch/*.py")),
        ("share/leftdrive_ros/config", glob("config/*.json")+glob("config/*.rviz")),
    ],
    entry_points={"console_scripts": [
        "perception = leftdrive_ros.nodes:perception_main",
        "driver = leftdrive_ros.nodes:driver_main",
        "evaluator = leftdrive_ros.evaluator:main",
        "actor = leftdrive_ros.evaluator:actor_main",
        "city_score = leftdrive_ros.city_evaluation:score_main",
        "city_view = leftdrive_ros.city_view:main",
    ]},
)
