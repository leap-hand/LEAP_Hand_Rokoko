from pathlib import Path
import runpy

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument, OpaqueFunction,
)
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

_pipeline = runpy.run_path(str(Path(__file__).resolve().parent / "_pipeline.py"))


def generate_launch_description():
    config_dir = Path(__file__).resolve().parent.parent / "config"

    def compose(context):
        value = lambda name: LaunchConfiguration(name).perform(context)
        side = value("side")
        verbose = value("verbose") == "true"
        args = [
            "--side", side,
            "--config", value("config"),
            "--target-prefix", "leap_preview",
            "--topic-prefix", "rokoko",
            "--duration-s", value("duration_s"),
        ]
        args.append("--show-viewer" if value("show_viewer") == "true"
                    else "--no-show-viewer")
        processes = _pipeline["console_events"](verbose)
        bridge_count, input_count = _pipeline["pipeline_publishers"]()
        if not bridge_count:
            processes.append(_pipeline["official_bridge"](__file__, verbose))
        input_args = ["--topic-prefix", "rokoko"]
        if not input_count:
            processes.append(Node(
                package="leap_teleop", executable="rokoko_input",
                arguments=input_args, output=_pipeline["process_output"](verbose),
            ))
        for hand in (("left", "right") if side == "both" else (side,)):
            calibration_args = _pipeline["calibration_arguments"](
                value("calibration_dir"), hand
            )
            processes.append(Node(
                package="leap_teleop", executable="leap_retargeter",
                name=f"leap_retargeter_{hand}_sim",
                arguments=[
                    "--side", hand,
                    "--retarget-config", str(config_dir / "leap_retargeter" / f"{hand}.yaml"),
                    "--topic-prefix", "rokoko",
                    "--preview", "--auto-calibrate",
                ] + calibration_args,
                output=_pipeline["process_output"](verbose),
            ))
        processes.append(Node(
            package="leap_teleop", executable="leap_sim_hands",
            arguments=args, output=_pipeline["process_output"](verbose, operator=True),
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
        DeclareLaunchArgument("side", default_value="both", choices=["left", "right", "both"]),
        DeclareLaunchArgument("config", default_value=str(config_dir / "leap_sim_hands/bimanual.yaml")),
        DeclareLaunchArgument("show_viewer", default_value="true", choices=["true", "false"]),
        DeclareLaunchArgument("duration_s", default_value="0"),
        OpaqueFunction(function=start),
    ])
