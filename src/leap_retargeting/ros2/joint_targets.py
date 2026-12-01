from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

import numpy as np
from sensor_msgs.msg import JointState

from ..contracts import (
    CommandFrame,
    LEAP_V1_ROS_JOINT_NAMES,
    validate_motor_command,
)
from ..rokoko.smartglove import HandSide
from ..session import SessionOutput, SessionState


@dataclass
class _Target:
    positions: np.ndarray | None = None
    stamp_ns: int = 0
    receipt_s: float = 0.0
    publisher: bytes | None = None
    error: str = ""
    fatal: str = ""
    ramp_start_s: float | None = None
    ramp_positions: np.ndarray = field(default_factory=lambda: np.zeros(16))


class RosJointTargets:
    def __init__(self, prefix: str = "leap_preview") -> None:
        if prefix not in {"leap_preview", "leap"}:
            raise ValueError("target prefix must be leap_preview or leap")
        self.prefix = prefix
        self.states = {side: _Target() for side in HandSide}
        self.stale_timeout_s = 0.15
        self.ramp_duration_s = 1.0
        self._lock = threading.Lock()
        self.node = None
        self._subscriptions = []

    def attach(self, node, sides=tuple(HandSide)) -> None:
        if self.node is not None:
            raise RuntimeError("target follower is already attached")
        self.node = node
        for side in sides:
            topic = f"/{self.prefix}/{side.value}/joint_targets"

            def receive(message, side=side, topic=topic):
                self._receive(side, topic, message)

            self._subscriptions.append(node.create_subscription(
                JointState, topic, receive, 1,
            ))
        node.get_logger().info(
            f"Following /{self.prefix}/left|right/joint_targets; "
            "finger calibration and solving run in leap_retargeter"
        )

    def _receive(self, side, topic, message) -> None:
        now_s = time.monotonic()
        with self._lock:
            state = self.states[side]
            if state.fatal:
                return
            try:
                owners = self.node.get_publishers_info_by_topic(topic)
                if len(owners) != 1:
                    state.fatal = "multiple target publishers; restart consumer"
                    raise ValueError(state.fatal)
                publisher = bytes(owners[0].endpoint_gid)
                if state.publisher is not None and publisher != state.publisher:
                    state.fatal = "retargeter restarted; restart consumer to re-home"
                    raise ValueError(state.fatal)
                if (message.header.frame_id != "leap_v1_model"
                        or tuple(message.name) != LEAP_V1_ROS_JOINT_NAMES):
                    raise ValueError("expected LEAP model radians in motor-ID order 0..15")
                positions = validate_motor_command(message.position, side)
                stamp = message.header.stamp.sec * 1_000_000_000 + message.header.stamp.nanosec
                age = (self.node.get_clock().now().nanoseconds - stamp) / 1e9
                if stamp <= 0 or not -0.02 <= age <= self.stale_timeout_s:
                    raise ValueError("target source is stale or future-dated")
                if stamp < state.stamp_ns:
                    raise ValueError("target timestamp went backwards")
                if stamp == state.stamp_ns:
                    if not np.array_equal(positions, state.positions):
                        raise ValueError("same target timestamp changed joint positions")
                    return  # Repeated delivery never refreshes an old target.
                state.publisher = publisher
                state.positions = positions
                state.stamp_ns = stamp
                state.receipt_s = now_s - max(0.0, age)
                state.error = ""
            except (ValueError, TypeError) as exc:
                state.error = str(exc)

    def pause(self, side, positions) -> None:
        measured = validate_motor_command(positions, side)
        with self._lock:
            state = self.states[side]
            state.ramp_positions = measured
            state.ramp_start_s = None

    def tick(self, side, *, now_s: float, ready: bool) -> SessionOutput:
        with self._lock:
            state = self.states[side]
            if state.error or state.fatal:
                state.ramp_start_s = None
                return SessionOutput(SessionState.ERROR, None, None, state.fatal or state.error)
            if state.positions is None:
                return SessionOutput(SessionState.WAITING_FRAME, None, None, "waiting for leap_retargeter target")
            age = now_s - state.receipt_s
            fresh = -0.02 <= age <= self.stale_timeout_s
            if not fresh:
                state.ramp_start_s = None
                return SessionOutput(SessionState.STALE, None, age, "retargeter target expired; holding simulation pose")
            if not ready:
                state.ramp_start_s = None
                return SessionOutput(SessionState.CALIBRATED_WAITING_READY, None, age, "waiting for operator enable")
            if state.ramp_start_s is None:
                state.ramp_start_s = now_s
            progress = (1.0 if self.ramp_duration_s == 0 else
                        min(1.0, max(0.0, now_s - state.ramp_start_s) / self.ramp_duration_s))
            positions = state.ramp_positions * (1.0 - progress) + state.positions * progress
            command = CommandFrame(side, state.stamp_ns, positions, 0.0)
            return SessionOutput(
                SessionState.TRACKING if progress == 1.0 else SessionState.RAMPING,
                command, age,
                "following shared retargeter target",
            )
