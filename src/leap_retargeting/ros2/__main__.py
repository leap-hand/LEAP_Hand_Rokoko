from __future__ import annotations

import sys


def main(argv=None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if not arguments or arguments[0] in ("-h", "--help"):
        print(
            "Usage: python -m leap_retargeting.ros2 {rokoko,retarget,hands,physical,calibrate} [options]\n"
            "Node modes also accept --ros-args. Calibration: calibrate --side left|right"
        )
        return 0
    if arguments[0] == "calibrate":
        # The coordinator owns its ROS context and child lifecycle. Dispatch
        # before importing/initializing rclpy so --help stays motor-free.
        from ..calibration import main as run

        try:
            return run(arguments[1:])
        except KeyboardInterrupt:
            return 0
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"ROS calibrate: {exc}", file=sys.stderr)
            return 1
    try:
        import rclpy
        from rclpy.executors import ExternalShutdownException
        from rclpy.utilities import remove_ros_args
    except ImportError as exc:
        print(
            f"ROS 2 unavailable: {exc}. Source your ROS 2 setup before using the Python 3.12 virtual environment.",
            file=sys.stderr,
        )
        return 1
    clean = remove_ros_args(args=["leap-ros2", *arguments])[1:]
    mode, rest = clean[0], clean[1:]
    if mode not in {"rokoko", "retarget", "hands", "physical"}:
        print(f"Unknown ROS node: {mode}", file=sys.stderr)
        return 2
    try:
        rclpy.init(args=["leap-ros2", *arguments])
        if mode == "rokoko":
            from .input_node import main as run
        elif mode == "retarget":
            from .retarget_node import main as run
        elif mode == "hands":
            from .sim_nodes import hands_main as run
        else:
            from .physical_control import main as run
        return run(rest)
    except (KeyboardInterrupt, ExternalShutdownException):
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"ROS {mode}: {exc}", file=sys.stderr)
        return 1
    finally:
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
