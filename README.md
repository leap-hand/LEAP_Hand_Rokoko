# LEAP Hand Retargeting with Rokoko Smartgloves

This repository contains ROS 2 retargeting, MuJoCo simulation, and real-world
deployment code for LEAP Hand v1 using Rokoko Smartgloves II. The gloves stream
over USB through the Rokoko Device SDK. A calibrated constrained inverse
kinematics (IK) solver computes the 16 joint targets for each hand in both
simulation and real-world deployment.

The constrained IK solver is implemented in
[`ik_solver.py`](src/leap_retargeting/ik_solver.py).
Weights and solver limits are configured under `ik:` in
[`left.yaml`](src/leap_teleop/config/leap_retargeter/left.yaml) and
[`right.yaml`](src/leap_teleop/config/leap_retargeter/right.yaml).

A seven-pose calibration records open, closed, pinch, and thumb-sweep poses for
each glove. The saved calibration is shared between simulation and deployment.
Capture and profile fitting are implemented in
[`calibration.py`](src/leap_retargeting/calibration.py).
For more information about LEAP Hand, see the [project website](https://v1.leaphand.com/).

https://github.com/user-attachments/assets/62c73aa0-8046-4206-a981-16862b3cb409

## Installation

This repository uses Ubuntu 24.04, ROS 2 Jazzy, Python 3.12, colcon, initialized
rosdep, and Python venv support (`sudo apt install python3-venv`). Install and
activate the Rokoko Device SDK and add `rokoko-sdk` and `rkk-hand-solver` to your
PATH. [Rokoko SDK installation](https://sdk.rokoko.com/)

Clone the repository and build the workspace.

```bash
git clone https://github.com/leap-hand/LEAP_Hand_Rokoko.git
cd LEAP_Hand_Rokoko
source /opt/ros/jazzy/setup.bash
rosdep install --from-paths src --ignore-src -r -y
scripts/setup_ros_workspace.sh --symlink-install
```

The setup script creates `.venv`, installs the pinned dependencies from
`requirements.txt` with pip, and builds the ROS packages. Repeat it after
changing launch files, ROS interfaces, or the driver.

## Rokoko Device SDK

Connect the gloves over USB and run the SDK in the first terminal.

```bash
rokoko-sdk --auto-stream-usb
```

## Calibration

In a second terminal, run the following commands from the repository root to
calibrate the left glove. Calibrate one glove at a time.

```bash
source /opt/ros/jazzy/setup.bash
source install/local_setup.bash
ros2 run leap_teleop leap_calibrate --side left
```

Repeat with `--side right` for the right glove. Simulation and real control
reuse the saved calibration profiles.
Profiles from the previous URDFs must be recaptured after this model update;
run calibration with `--replace` for each side.

## Simulation

After calibration, visualize live glove retargeting in MuJoCo from the same terminal.

```bash
ros2 launch leap_teleop sim.launch.py side:=left
```

Use `side:=right` for the right hand or `side:=both` for both hands. Simulation
starts automatically when valid glove targets arrive. Use Ctrl+C to exit.

## Real-world deployment

Stop the simulation before starting physical control. With motors unpowered,
verify each glove's side and ID, and trace each serial adapter to its hand.
List the connected USB serial devices:

```bash
ls -l /dev/serial/by-id/
```

In `config/hardware.yaml`, set only the `port` for each selected hand to its
stable LEAP adapter path from this listing. Use the USB-to-serial adapter connected
to that LEAP hand. Each selected physical hand
requires a saved calibration. The launch reads the glove ID from that calibration
automatically and checks it against live input. Commission each hand individually
before using both, then launch the selected side (`left`, `right`, or `both`).

```bash
ros2 launch leap_teleop real.launch.py side:=left
```

Startup configures the motor mode, gains, and current with torque off.
Press Enter in the launching terminal when READY to start. Press Enter again
to disable torque, or use Ctrl+C to exit.

## Citing

This effort was led by [Sri Anumakonda](https://srianumakonda.com/) with advising
by [Kenneth Shaw](https://kennyshaw.net/) and [Deepak Pathak](https://www.cs.cmu.edu/~dpathak/).

If you find LEAP Hand or this codebase useful in your research, please cite
the LEAP Hand paper.

```bibtex
@article{shaw2023leaphand,
  title={LEAP Hand: Low-Cost, Efficient, and Anthropomorphic Hand for Robot Learning},
  author={Shaw, Kenneth and Agarwal, Ananye and Pathak, Deepak},
  journal={Robotics: Science and Systems (RSS)},
  year={2023}
}
```

Project-owned code is provided **as-is** under the [MIT License](LICENSE), with
bundled components retaining their upstream licenses.

## Acknowledgements

This implementation builds on the following projects.

- [Rokoko ROS 2 Bridge](https://github.com/Rokoko/rokoko-ros2-bridge)
- [LEAP Hand API](https://github.com/leap-hand/LEAP_Hand_API)
- [dex-retargeting](https://github.com/dexsuite/dex-retargeting)
