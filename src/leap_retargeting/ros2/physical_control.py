from __future__ import annotations

import argparse
import json
import math
import time
import uuid
from pathlib import Path

import rclpy
import yaml
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import JointState
from std_msgs.msg import String

from ..contracts import LEAP_V1_ROS_JOINT_NAMES
from ..terminal_control import OperatorConsole, TerminalControl

SIDES = ("left", "right")


class PhysicalController(Node):
    """Publish expiring operator permits while selected sides remain ready."""

    def __init__(self, args):
        super().__init__("leap_physical_control")
        self.args = args
        self.sides = (args.side,) if args.side != "both" else SIDES
        self.states = {}
        self.commands = {}
        self.command_stamps = {}
        self.phase = "waiting"
        self.token = ""
        self.sequence = 0
        self.started_s = 0.0
        self.started_sides = set()
        self.last_detail = ""
        self.console = OperatorConsole()
        self._closed = False
        self.permits = {
            side: self.create_publisher(String, f"/leap/{side}/permit", 1)
            for side in self.sides
        }
        self.status = self.create_publisher(
            String, "/leap/physical/state",
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
        )
        for side in self.sides:
            self.create_subscription(
                String, f"/leap/{side}/state",
                lambda message, side=side: self._state(side, message),
                QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
            )
            self.create_subscription(
                JointState, f"/leap/{side}/cmd_leap",
                lambda message, side=side: self._command(side, message), 1,
            )
        try:
            self.control = TerminalControl()
        except BaseException:
            self.destroy_node()
            raise
        self.create_timer(1.0 / args.control_hz, self._tick)
        self._publish_permit(False)
        self._notice("Torque OFF. Waiting for glove targets and hand drivers.",
                     state="WAITING", immediate=True)

    def _hands(self):
        return "both" if len(self.sides) == 2 else self.sides[0]

    def _state(self, side, message):
        self.states[side] = (message.data, time.monotonic())

    def _command(self, side, message):
        stamp = message.header.stamp.sec * 1_000_000_000 + message.header.stamp.nanosec
        age = (self.get_clock().now().nanoseconds - stamp) / 1e9
        valid = (
            message.header.frame_id == "leap_v1_servo"
            and list(message.name) == list(LEAP_V1_ROS_JOINT_NAMES)
            and len(message.position) == 16
            and all(math.isfinite(v) and 0 <= v <= 2 * math.pi for v in message.position)
            and stamp > 0
            and -0.02 <= age <= self.args.command_timeout_s
        )
        if valid:
            if stamp <= self.command_stamps.get(side, 0):
                return
            self.commands[side] = time.monotonic() - max(0.0, age)
            self.command_stamps[side] = stamp
        else:
            self.commands.pop(side, None)
            self.command_stamps.pop(side, None)
            if self.token:
                self._stop(f"invalid {side} joint target")

    def _unready(self, now):
        for side in self.sides:
            state, received = self.states.get(side, ("missing", -float("inf")))
            if now - received > self.args.driver_timeout_s:
                return f"waiting for {side} driver status"
            if self.count_publishers(f"/leap/{side}/state") != 1:
                return f"require exactly one {side} driver"
            if self.count_publishers(f"/leap/{side}/cmd_leap") != 1:
                return f"require exactly one {side} retargeter"
            if now - self.commands.get(side, -float("inf")) > self.args.command_timeout_s:
                return f"waiting for fresh {side} target"
            if self.phase == "active" and state != "tracking":
                return f"{side} driver stopped tracking ({state})"
            if self.phase == "starting":
                if state == "tracking":
                    self.started_sides.add(side)
                elif state != "disabled" or side in self.started_sides:
                    return f"{side} driver rejected the start ({state})"
            if self.phase in ("waiting", "ready") and state != "disabled":
                return f"waiting for {side} torque-off status ({state})"
        return ""

    def _publish_permit(self, enabled):
        self.sequence += 1
        message = String(data=json.dumps({
            "enabled": enabled,
            "token": self.token,
            "sequence": self.sequence,
            "stamp_ns": self.get_clock().now().nanoseconds,
        }))
        for publisher in self.permits.values():
            publisher.publish(message)

    def _notice(self, detail, *, state=None, immediate=False):
        if detail != self.last_detail:
            self.get_logger().info(detail)
            self.last_detail = detail
        self.console.show(state or self.phase.upper(), detail, immediate=immediate)
        self.status.publish(String(data=self.phase))

    def _stop(self, reason):
        self.token = ""
        self.phase = "waiting"
        self.started_sides.clear()
        self._publish_permit(False)
        self._notice(f"Stopping {self._hands()} hand(s): {reason}. Press Enter to restart when READY.",
                     state="STOPPED" if reason == "operator stop" else "FAULT", immediate=True)

    def _tick(self):
        try:
            clicked = self.control.poll()
        except (RuntimeError, OSError):
            self._stop("operator terminal input failed")
            raise
        now = time.monotonic()
        reason = self._unready(now)
        if self.token:
            if clicked or reason:
                self._stop("operator stop" if clicked else reason)
                return
            if self.phase == "starting":
                if self.started_sides == set(self.sides):
                    self.phase = "active"
                elif now - self.started_s > self.args.start_timeout_s:
                    self._stop(f"{self._hands()} driver(s) did not acknowledge tracking in time")
                    return
            if self.phase == "active":
                self._notice(f"{self._hands()} hand(s) tracking. Press Enter to disable torque.", state="ACTIVE")
            self._publish_permit(True)
            return
        if reason:
            self.phase = "waiting"
            self._publish_permit(False)
            self._notice(reason + ("; Enter ignored" if clicked else ""),
                         state="WAITING", immediate=clicked)
            return
        self.phase = "ready"
        if clicked:
            # Never queue a click made before every selected side was ready.
            self.token = str(uuid.uuid4())
            self.started_s = now
            self.started_sides.clear()
            self.phase = "starting"
            self._publish_permit(True)
            self._notice(f"Starting {self._hands()} hand(s) from measured positions", immediate=True)
        else:
            self._publish_permit(False)
            self._notice(f"{self._hands()} hand(s) ready. Press Enter in this terminal to start. Torque OFF.")

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            if self.context.ok():
                try:
                    self._publish_permit(False)
                except RuntimeError:
                    # SIGINT may invalidate the context between the check and
                    # publish. Drivers also expire permits and disable on exit.
                    if self.context.ok():
                        raise
        finally:
            try:
                self.control.close()
            finally:
                self.destroy_node()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", choices=("left", "right", "both"), default="both")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    settings = yaml.safe_load(args.config.read_text())
    defaults = {
        "control_hz": 60.0, "command_timeout_s": 0.15,
        "driver_timeout_s": 0.25, "start_timeout_s": 1.0,
    }
    if not isinstance(settings, dict) or set(settings) - set(defaults):
        parser.error("physical config must contain only " + ", ".join(defaults))
    for key, default in defaults.items():
        value = settings.get(key, default)
        upper = 500 if key == "control_hz" else (5 if key == "start_timeout_s" else default)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not 0 < value <= upper
        ):
            parser.error(f"{key} must be finite, positive, and <= {upper}")
        setattr(args, key, float(value))
    runner = PhysicalController(args)
    try:
        rclpy.spin(runner)
    finally:
        runner.close()
    return 0
