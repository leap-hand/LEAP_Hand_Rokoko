#!/usr/bin/env bash
# Install locked Python dependencies and build ROS; LEAP assets are bundled.
set -euo pipefail

leap_workspace_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ "${1:-}" == "--help" ]]; then
  cat <<'EOF'
Usage: scripts/setup_ros_workspace.sh [colcon build options]

Requires ROS 2 Jazzy, colcon, and Python 3.12 at /usr/bin/python3 with
venv support (python3-venv on Ubuntu). Run rosdep install --from-paths src
--ignore-src -r -y first. Creates .venv, installs the pinned dependencies
from requirements.txt and the editable project, then builds the ROS workspace.
The Rokoko and LEAP ROS packages are included under src/ with their licenses
and source provenance. No SDK, serial device, or robot is started.

After building: source install/local_setup.bash
EOF
  exit 0
fi

if ! command -v colcon >/dev/null; then
  echo "Missing colcon. Install ROS Jazzy's colcon first." >&2
  exit 1
fi
if [[ ! -x /usr/bin/python3 ]] ||
  ! /usr/bin/python3 -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))'; then
  echo "Python 3.12 is required at /usr/bin/python3." >&2
  exit 1
fi
if ! /usr/bin/python3 -c 'import ensurepip' 2>/dev/null; then
  echo "Missing Python venv support. Run: sudo apt install python3-venv" >&2
  exit 1
fi
if [[ "${ROS_DISTRO:-}" != "jazzy" ]]; then
  if [[ ! -f /opt/ros/jazzy/setup.bash ]]; then
    echo "Source a ROS 2 Jazzy installation before running this script." >&2
    exit 1
  fi
  set +u
  source /opt/ros/jazzy/setup.bash
  set -u
fi

cd -- "$leap_workspace_root"
/usr/bin/python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install --no-deps -e .

# Keep the project venv off PATH for the ROS interface build.
colcon build "$@"
echo "Workspace built. Run: source $leap_workspace_root/install/local_setup.bash"
