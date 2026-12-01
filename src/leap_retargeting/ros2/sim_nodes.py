from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import rclpy
import yaml
from sensor_msgs.msg import JointState

from ..contracts import LEAP_V1_ROS_JOINT_NAMES
from ..terminal_control import OperatorConsole
from ..session import SessionState
from ..mujoco_runtime import BimanualMujocoRuntime
from ..rokoko.smartglove import HandSide
from .joint_targets import RosJointTargets
from .observations import RosObservationSource


def hands_main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--side', choices=('left', 'right', 'both'), default='both')
    parser.add_argument('--show-viewer', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--duration-s', type=float, default=0.)
    parser.add_argument('--topic-prefix', default='rokoko')
    parser.add_argument('--target-prefix', choices=('leap_preview',), default='leap_preview')
    args = parser.parse_args(argv)
    settings = {}
    if args.config:
        settings = yaml.safe_load(args.config.read_text()) or {}
        if not isinstance(settings, dict):
            parser.error('simulation config must be a mapping')
    rates = {name: float(settings.get(name, default)) for name, default in (
        ('rate_hz',30.),('viewer_sync_hz',60.),('stale_timeout_s',.15),('ramp_duration_s',1.))}
    if any(not np.isfinite(x) or x <= 0 for x in rates.values()):
        parser.error('simulation rates and timeouts must be finite and positive')
    max_velocity = float(settings.get('max_velocity', 1.5))
    if not np.isfinite(max_velocity) or not 0 < max_velocity <= 4.8:
        parser.error('max_velocity must be in (0, 4.8] rad/s')
    if not np.isfinite(args.duration_s) or args.duration_s < 0:
        parser.error('duration must be finite and nonnegative')
    sides = tuple(HandSide) if args.side == 'both' else (HandSide.parse(args.side),)
    runtime = BimanualMujocoRuntime()
    source = RosObservationSource('leap_sim_hands',topic_prefix=args.topic_prefix,allow_simulated=True)
    targets = RosJointTargets(args.target_prefix)
    targets.stale_timeout_s = rates['stale_timeout_s']
    targets.ramp_duration_s = rates['ramp_duration_s']
    viewer = None
    commands = ticks = 0
    started = time.monotonic()
    previous = {}
    consoles = {side: OperatorConsole(f"LEAP {side.value}") for side in sides}
    try:
        targets.attach(source.node,sides)
        publishers = {side: source.node.create_publisher(JointState,f'/leap_sim/{side.value}/joint_states',1) for side in sides}
        if args.show_viewer:
            import mujoco.viewer
            viewer = mujoco.viewer.launch_passive(runtime.model,runtime.data)
            viewer.cam.distance = .75
            viewer.cam.azimuth = 90
            viewer.cam.elevation = -35
            viewer.cam.lookat[:] = (0.,0.,.12)
        source.start()
        period = 1./max(rates['rate_hz'],rates['viewer_sync_hz'])
        next_control = started
        last_control = time.monotonic()
        print('SIMULATION ONLY: shared hand targets; no serial devices or motor control',flush=True)
        print('Starts automatically when valid glove targets arrive. Ctrl+C to exit.',flush=True)
        while rclpy.ok() and (viewer is None or viewer.is_running()):
            now = time.monotonic()
            if args.duration_s and now-started >= args.duration_s:
                break
            source.latest()
            if now >= next_control:
                # Never accumulate a large catch-up step after an input gap.
                dt = min(max(0.0, now - last_control), 1.0 / rates['rate_hz'])
                last_control = now
                ticks += 1
                next_control = max(next_control + 1./rates['rate_hz'], now)
                for side in sides:
                    result = targets.tick(side,now_s=now,ready=True)
                    detail = (result.state,result.detail)
                    if previous.get(side) != detail:
                        source.node.get_logger().info(f'{side.value}: {result.state.value}: {result.detail}')
                        previous[side] = detail
                    if result.state in (SessionState.TRACKING, SessionState.RAMPING):
                        consoles[side].show('ACTIVE', 'Following glove targets.')
                    else:
                        explanation = ('Waiting for a valid glove target; check SDK and calibration.'
                                       if result.state is SessionState.WAITING_FRAME else result.detail)
                        consoles[side].show('WAITING', explanation,
                                            immediate=result.state is SessionState.ERROR)
                    if result.command is not None:
                        current = runtime.state(side).positions_rad
                        step = min(0.08, max_velocity * dt)
                        limited = current + np.clip(result.command.positions_rad - current, -step, step)
                        runtime.set_command(side,limited)
                        commands += 1
                    message = JointState()
                    message.header.stamp = source.node.get_clock().now().to_msg()
                    message.name = list(LEAP_V1_ROS_JOINT_NAMES)
                    message.position = runtime.state(side).positions_rad.tolist()
                    publishers[side].publish(message)
            if viewer is not None:
                viewer.sync()
            time.sleep(max(0.,period-(time.monotonic()-now)))
    finally:
        if viewer is not None:
            viewer.close()
        source.close()
    elapsed = max(time.monotonic()-started,1e-6)
    print(f'simulation: {ticks/elapsed:.2f} ticks/s, {commands} applied hand targets',flush=True)
    return 0
