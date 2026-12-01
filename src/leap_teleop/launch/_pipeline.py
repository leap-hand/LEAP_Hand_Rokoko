import atexit
import logging
import os
import subprocess
from pathlib import Path
import socket
import time

from launch.actions import EmitEvent, IncludeLaunchDescription, RegisterEventHandler
from launch.event_handlers import OnProcessExit, OnProcessIO
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource


def workspace_root():
    try:
        import leap_retargeting
        return Path(leap_retargeting.__file__).resolve().parents[2]
    except ModuleNotFoundError:
        # ros2 launch uses system Python; editable application dependencies live
        # in .venv. Both source and installed copies reside under this checkout.
        for parent in Path(__file__).resolve().parents:
            if (parent / 'src/leap_retargeting/__init__.py').is_file() and (parent / 'pyproject.toml').is_file():
                return parent
        raise RuntimeError('Cannot locate the editable leap-retargeting workspace')


def calibration_directory(launch_file):
    return workspace_root() / '.local/calibration'


def calibration_profile(directory, side, *, required=False):
    path = Path(directory).expanduser().resolve() / f'{side}.json' if directory else None
    if path is None or not path.exists():
        if required:
            raise ValueError(
                f'Missing saved {side} calibration; run '
                f'ros2 run leap_teleop leap_calibrate --side {side}'
            )
        return None
    # Validate with the application interpreter, not system ROS Python. This
    # imports the profile loader only; it cannot start nodes or access motors.
    result = subprocess.run([
        str(workspace_root() / '.venv/bin/python'), '-B', '-c',
        'import sys; from leap_retargeting.calibration import load_profile; '
        'print(load_profile(sys.argv[1], sys.argv[2])["device_id"])',
        str(path), side,
    ], capture_output=True, text=True, timeout=30)
    if result.returncode:
        raise ValueError(f'Invalid {side} calibration profile {path}: {result.stderr.strip()}')
    return path, int(result.stdout.strip())


def calibration_arguments(directory, side):
    profile = calibration_profile(directory, side)
    return ['--pose-calibration', str(profile[0])] if profile is not None else []


class PipelineLease:
    """Serialize managed sessions, including their graph-discovery/startup gap."""

    def __init__(self):
        self.socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            self.socket.bind(
                '\0leap_teleop_pipeline_' + str(os.getuid()) + '_'
                + os.environ.get('ROS_DOMAIN_ID', '0')
            )
        except OSError as exc:
            self.socket.close()
            raise RuntimeError(
                'Another managed LEAP sim/real launch owns this ROS domain; '
                'stop it before starting a new hand-control session.'
            ) from exc
        # Keep the lease until the launch process exits, after child teardown.
        atexit.register(self.close)

    def close(self, context=None):
        self.socket.close()
        atexit.unregister(self.close)
        return []


def pipeline_publishers():
    import rclpy
    from rclpy.context import Context
    from rclpy.executors import SingleThreadedExecutor

    ros_context = Context()
    rclpy.init(args=[], context=ros_context)
    probe = None
    executor = None
    counts = [0, 0, 0]
    try:
        probe = rclpy.create_node(
            f'leap_pipeline_probe_{os.getpid()}', context=ros_context,
            enable_rosout=False, start_parameter_services=False,
        )
        executor = SingleThreadedExecutor(context=ros_context)
        executor.add_node(probe)
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.1)
            for index, topic in enumerate((
                '/rkk_hand_bridge/hand/joints',
                '/rokoko/left/observation', '/rokoko/right/observation',
            )):
                counts[index] = max(counts[index], probe.count_publishers(topic))
        if any(count > 1 for count in counts):
            raise RuntimeError(f'Duplicate Rokoko pipeline publishers: {counts}')
        return counts[0], max(counts[1:])
    finally:
        if executor is not None:
            executor.shutdown()
        if probe is not None:
            probe.destroy_node()
        ros_context.shutdown()


def process_output(verbose, *, operator=False):
    if verbose:
        return 'both'
    # Unlike the string 'log', this also removes stderr from the screen.
    return {'both': 'log', 'stdout': 'screen'} if operator else {'both': 'log'}


def console_events(verbose):
    """Keep full child logs, show operator stdout and immediate backend errors."""
    if verbose:
        return []
    import launch.logging

    class LifecycleFilter(logging.Filter):
        def filter(self, record):
            return not record.getMessage().startswith((
                'process started with pid', 'process has finished cleanly', 'sending signal ',
            ))

    screen = launch.logging.launch_config.get_screen_handler()
    if getattr(screen, '_leap_console_installed', False):
        return []
    screen._leap_console_installed = True
    screen.addFilter(LifecycleFilter())
    print(f'[LEAP] Detailed logs: {launch.logging.launch_config.log_dir}', flush=True)
    buffers, reported = {}, {}

    def output(event):
        key = (event.pid, event.from_stderr)
        text = buffers.get(key, '') + event.text.decode('utf-8', errors='replace')
        lines = text.split('\n')
        buffers[key] = lines.pop()[-8192:]
        for line in lines:
            if any(marker in line for marker in ('[ERROR]', '[FATAL]', 'ERROR:', 'Traceback (')):
                now = time.monotonic()
                if now - reported.get(key, -float('inf')) >= 5:
                    print(f'[LEAP] ERROR ({event.process_name}): {line.strip()} (details in logs)', flush=True)
                    reported[key] = now
        return []

    return [RegisterEventHandler(OnProcessIO(on_stdout=output, on_stderr=output))]


def official_bridge(launch_file, verbose=False):
    return IncludeLaunchDescription(PythonLaunchDescriptionSource(
        str(Path(launch_file).resolve().parent / 'rokoko.launch.py')
    ), launch_arguments={'verbose': str(verbose).lower()}.items())


def shutdown_on_child_exit():
    # Covers included solver/bridge children as well as direct Nodes, but does
    # not observe or terminate independently running publishers we merely reuse.
    return RegisterEventHandler(OnProcessExit(on_exit=[
        EmitEvent(event=Shutdown(reason='A managed LEAP pipeline child exited'))
    ]))
