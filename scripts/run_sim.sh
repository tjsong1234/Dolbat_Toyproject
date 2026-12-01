#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
build=1
args=()
for arg in "$@"; do
  case $arg in
    --no-build) build=0 ;;
    -h|--help) cat <<'HELP'
Usage: scripts/run_sim.sh [--no-build] [name:=value ...]
  track:=fixed|procedural  seed:=7  frames:=0 (until exit)
  mode:=sync|realtime  view:=chase|top|side|driver  record:=true|false
  display:=auto|true|false  camera_pitch_offset_deg:=0.0
  output_dir:=/absolute/path  speed_mps:=0.6  webots_batch:=true|false
First run prepares dependencies and builds the ROS workspace.
HELP
      exit 0 ;;
    *:=*) args+=("$arg") ;;
    *) echo "Unknown option: $arg" >&2; exit 2 ;;
  esac
done
bash "$root/scripts/setup_ubuntu.sh" --check-only || bash "$root/scripts/setup_ubuntu.sh"
bash "$root/scripts/setup_webots.sh"
export WEBOTS_HOME="${WEBOTS_HOME:-/usr/local/webots}"
export PYTHONNOUSERSITE=1 ROS_LOCALHOST_ONLY="${ROS_LOCALHOST_ONLY:-1}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
set +u
source /opt/ros/humble/setup.bash
set -u
cd "$root/ros2_ws"
if (( build )); then
  /usr/bin/colcon build --symlink-install --packages-up-to dolbat_sim \
    --event-handlers console_direct+ --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3
fi
set +u
source install/setup.bash
set -u
cd "$root"
exec ros2 launch dolbat_sim simulation.launch.py \
  "output_dir:=$root/outputs/sim_$(date +%Y%m%d_%H%M%S)_$$" "${args[@]}"
