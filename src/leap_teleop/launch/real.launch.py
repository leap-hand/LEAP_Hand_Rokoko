import os
from pathlib import Path
import runpy

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument, OpaqueFunction,
)
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

_pipeline = runpy.run_path(str(Path(__file__).resolve().parent / "_pipeline.py"))


def _readable_file(path, label):
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file() or not os.access(resolved, os.R_OK):
        raise ValueError(f"{label} must be a readable file: {resolved}")
    return resolved


def _load_bindings(path):
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid hardware bindings YAML {path}: {exc}") from exc
    if not isinstance(data, dict) or set(data) != {"hands"}:
        raise ValueError("hardware config must contain only hands")
    hands = data["hands"]
    if not isinstance(hands, dict):
        raise ValueError("hardware config hands must be a mapping")
    return data


def generate_launch_description():
    def compose(context):
        value = lambda name: LaunchConfiguration(name).perform(context)
        side = value("side")
        verbose = value("verbose") == "true"
        selected = ("left", "right") if side == "both" else (side,)
        repo_config = _pipeline["workspace_root"]() / "config" / "hardware.yaml"
        bindings_path = _readable_file(value("config") or repo_config, "hardware config")
        bindings = _load_bindings(bindings_path)
        hand_bindings = bindings["hands"]

        resolved = {}
        calibration_args = {}
        ids = set()
        ports = set()
        for hand in selected:
            record = hand_bindings.get(hand)
            if not isinstance(record, dict) or set(record) != {"port"}:
                raise ValueError(
                    f"hardware config hands.{hand} needs only port; "
                    "the glove ID comes from saved calibration"
                )
            profile_path, identifier = _pipeline["calibration_profile"](
                value("calibration_dir"), hand, required=True,
            )
            port = Path(record["port"]).expanduser() if isinstance(record["port"], str) else None
            if port is None or not str(port) or not port.is_char_device():
                raise ValueError(f"hands.{hand}.port must name a character device")
            port = port.resolve()
            if not os.access(port, os.R_OK | os.W_OK):
                raise ValueError(f"hands.{hand}.port must be readable and writable: {port}")
            if identifier in ids:
                raise ValueError("selected glove IDs must be distinct")
            if port in ports:
                raise ValueError("selected hand ports must be distinct")
            ids.add(identifier)
            ports.add(port)
            resolved[hand] = (identifier, port)
            calibration_args[hand] = ["--pose-calibration", str(profile_path)]

        teleop_share = Path(get_package_share_directory("leap_teleop"))
        hand_share = Path(get_package_share_directory("leap_hand"))
        config_files = {
            "driver": _readable_file(hand_share / "config/leaphand_node.yaml", "driver config"),
            "physical": _readable_file(teleop_share / "config/leap_physical/bimanual.yaml", "physical config"),
            "input": _readable_file(teleop_share / "config/rokoko_input/runtime.yaml", "input config"),
        }
        retarget_configs = {
            hand: _readable_file(
                teleop_share / "config/leap_retargeter" / f"{hand}.yaml",
                f"{hand} retargeter config",
            )
            for hand in selected
        }

        bridge_count, input_count = _pipeline["pipeline_publishers"]()
        processes = _pipeline["console_events"](verbose)
        if not bridge_count:
            processes.append(_pipeline["official_bridge"](__file__, verbose))
        if not input_count:
            processes.append(Node(
                package="leap_teleop", executable="rokoko_input",
                arguments=[
                    "--config", str(config_files["input"]),
                    "--official-hand-topic", "/rkk_hand_bridge/hand/joints",
                    "--topic-prefix", "rokoko",
                ], output=_pipeline["process_output"](verbose),
            ))
        for hand in selected:
            identifier, port = resolved[hand]
            processes.append(Node(
                package="leap_hand", executable="leaphand_node.py",
                namespace=f"leap/{hand}", name="leaphand_node",
                parameters=[str(config_files["driver"]), {
                    "port": str(port), "operator_control": True,
                }],
                remappings=[("/leap/physical/permit", f"/leap/{hand}/permit")],
                output=_pipeline["process_output"](verbose),
            ))
            processes.append(Node(
                package="leap_teleop", executable="leap_retargeter",
                name=f"leap_retargeter_{hand}",
                arguments=[
                    "--side", hand, "--glove-id", str(identifier),
                    "--retarget-config", str(retarget_configs[hand]),
                    "--topic-prefix", "rokoko", "--auto-calibrate",
                ] + calibration_args[hand], output=_pipeline["process_output"](verbose),
            ))
        processes.append(Node(
            package="leap_teleop", executable="leap_physical_control",
            arguments=[
                "--config", str(config_files["physical"]),
                "--side", side,
            ], output=_pipeline["process_output"](verbose, operator=True),
            output_format="{line}",
        ))
        return [_pipeline["shutdown_on_child_exit"]()] + processes

    def start(context):
        lease = _pipeline["PipelineLease"]()
        try:
            actions = compose(context)
        except BaseException:
            lease.close()
            raise
        return actions

    return LaunchDescription([
        DeclareLaunchArgument("verbose", default_value="false", choices=["true", "false"]),
        DeclareLaunchArgument("calibration_dir", default_value=str(
            _pipeline["calibration_directory"](__file__))),
        DeclareLaunchArgument("side", choices=["left", "right", "both"]),
        DeclareLaunchArgument(
            "config", default_value=str(_pipeline["workspace_root"]() / "config" / "hardware.yaml"),
        ),
        OpaqueFunction(function=start),
    ])
