from pathlib import Path
import runpy

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

_pipeline = runpy.run_path(str(Path(__file__).resolve().parent / "_pipeline.py"))


def generate_launch_description():
    def compose(context):
        verbose = LaunchConfiguration("verbose").perform(context) == "true"
        output = _pipeline["process_output"](verbose)
        solver = ExecuteProcess(
            cmd=[
                "rkk-hand-solver", "--no-driver", "--emit-openxr",
                "--rgmp-addr", "127.0.0.1:12276",
                "--listen", "127.0.0.1:12277",
            ], output=output,
        )
        # All other parameters retain the upstream node's defaults.
        bridge = Node(
            package="rkk_hand_bridge", executable="bridge_node", name="rkk_hand_bridge",
            parameters=[{"solver_host": "127.0.0.1", "solver_port": 12277}],
            output=output,
        )
        return (_pipeline["console_events"](verbose)
                + [_pipeline["shutdown_on_child_exit"](), solver, bridge])

    return LaunchDescription([
        DeclareLaunchArgument("verbose", default_value="false", choices=["true", "false"]),
        OpaqueFunction(function=compose),
    ])
