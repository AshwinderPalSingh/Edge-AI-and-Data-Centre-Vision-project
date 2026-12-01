#!/usr/bin/env bash
set -eo pipefail
leftdrive_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$leftdrive_root"
source /opt/ros/humble/setup.bash
source install/setup.bash
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-54}
export GAZEBO_MASTER_URI=${LEFTDRIVE_MASTER:-http://127.0.0.1:11460}
export OMP_WAIT_POLICY=PASSIVE
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-2}
exec ros2 launch leftdrive_ros mission.launch.py "$@"
