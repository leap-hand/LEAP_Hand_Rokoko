from __future__ import annotations

import argparse
import math
import threading
import time
import uuid
from pathlib import Path
from dataclasses import replace

import numpy as np
import rclpy
import yaml
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from geometry_msgs.msg import Pose, PoseArray
from rclpy.node import Node
from std_msgs.msg import String

from ..contracts import KeypointFrame
from ..rokoko.smartglove import HandSide
from ..rokoko.teleop_input import LiveTeleopSource, TeleopFrame
from .observations import encode_observation, observation_qos, topic_name


# XrHandJointEXT order: wrist, thumb CMC/MCP/IP/tip, then MCP/PIP/DIP/tip
# for each remaining finger. Palm and the four non-thumb metacarpals are omitted.
MEDIAPIPE_INDICES = (
    1,
    2,
    3,
    4,
    5,
    7,
    8,
    9,
    10,
    12,
    13,
    14,
    15,
    17,
    18,
    19,
    20,
    22,
    23,
    24,
    25,
)
_HAND_TIMEOUT_S = 0.15
_HAND_RAW_SKEW_S = 0.10


def hand_frame(message, *, receipt_time_s: float) -> KeypointFrame:
    """Preserve the bridge's ROS parent axes and OpenXR wrist bone orientation.

    The bridge applies its XR-to-ROS rotation and optional yaw to both positions
    and orientations. Subtracting the wrist origin changes only translation;
    do not rotate points again or replace its quaternion with a different
    sensor orientation. This quaternion describes OpenXR bone axes, not SDK Newton
    bone axes. LEAP's RetargetSession currently uses positions and derives its
    palm basis geometrically; orientation remains available to visualization
    and consumers that understand the native convention.
    """
    if message.hand not in (message.HAND_LEFT, message.HAND_RIGHT):
        raise ValueError("official bridge did not identify a left or right hand")
    if len(message.joints) != 26:
        raise ValueError("official bridge must publish 26 OpenXR joints")
    side = HandSide.LEFT if message.hand == message.HAND_LEFT else HandSide.RIGHT
    points = np.asarray(
        [(pose.position.x, pose.position.y, pose.position.z) for pose in message.joints]
    )
    local = points[list(MEDIAPIPE_INDICES)] - points[1]
    wrist = message.joints[1].orientation
    return KeypointFrame(
        side,
        receipt_time_s,
        int(message.timestamp_us),
        local,
        device_id=int(message.device_id),
        wrist_orientation_xyzw=np.asarray((wrist.x, wrist.y, wrist.z, wrist.w)),
    )


class OfficialHands:
    """Latest official hand frames, joined with validated raw glove samples."""

    def __init__(self, node, topic: str) -> None:
        try:
            from rkk_hand_msgs.msg import HandJoints
        except ImportError as exc:
            raise RuntimeError(
                "Build the ROS workspace and source install/setup.bash to use "
                "Rokoko's official rkk_hand_msgs package"
            ) from exc
        self.node = node
        self._topic = topic
        self._lock = threading.RLock()
        self._closed = False
        self._frames: dict[HandSide, KeypointFrame] = {}
        self._error = ""
        self._join_error = ""
        self._fatal_error = ""
        self._publisher_gid: bytes | None = None
        self._owners: dict[HandSide, int] = {}
        self._timestamps: dict[HandSide, int] = {}
        qos = observation_qos()
        # Upstream multiplexes both hands on one topic; a one-slot reader can
        # discard the left sample when the right sample arrives in the same burst.
        qos.depth = 2
        self.subscription = node.create_subscription(
            HandJoints, topic, self._receive, qos
        )

    def _receive(self, message) -> None:
        with self._lock:
            self._receive_locked(message)

    @property
    def frames(self) -> dict[HandSide, KeypointFrame]:
        with self._lock:
            return dict(self._frames)

    @property
    def error(self) -> str:
        with self._lock:
            return self._error or self._join_error

    @property
    def fatal_error(self) -> str:
        with self._lock:
            return self._fatal_error

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._frames.clear()
        self.node.destroy_subscription(self.subscription)

    def _receive_locked(self, message) -> None:
        if self._closed or self._fatal_error:
            return
        side = None
        try:
            publishers = self.node.get_publishers_info_by_topic(
                self._topic
            )
            if len(publishers) != 1:
                raise ValueError(
                    "exactly one publisher must own the official hand topic"
                )
            if message.hand in (message.HAND_LEFT, message.HAND_RIGHT):
                side = (
                    HandSide.LEFT
                    if message.hand == message.HAND_LEFT
                    else HandSide.RIGHT
                )
            gid = bytes(publishers[0].endpoint_gid)
            if self._publisher_gid is not None and gid != self._publisher_gid:
                self._fatal_error = (
                    "official bridge restarted; restart input and re-home"
                )
                self._frames.clear()
                return
            self._publisher_gid = gid
            stamp_ns = (
                message.header.stamp.sec * 1_000_000_000 + message.header.stamp.nanosec
            )
            age_s = (self.node.get_clock().now().nanoseconds - stamp_ns) / 1e9
            if stamp_ns <= 0 or not -0.02 <= age_s <= _HAND_TIMEOUT_S:
                raise ValueError("official hand is stale or its ROS clock differs")
            frame = hand_frame(
                message, receipt_time_s=time.monotonic() - max(0.0, age_s)
            )
            side = frame.side
            owner = self._owners.get(side)
            previous = self._timestamps.get(side)
            if owner is not None and owner != frame.device_id:
                self._fatal_error = (
                    f"official {side.value} glove changed; restart input and re-home"
                )
            elif previous is not None and frame.sequence < previous:
                self._fatal_error = f"official {side.value} source clock reset; restart input and re-home"
            if self._fatal_error:
                self._frames.clear()
                return
            if previous == frame.sequence:
                return  # A repeated timestamp cannot refresh an old sample.
            self._frames[side] = frame
            self._owners[side] = frame.device_id
            self._timestamps[side] = frame.sequence
            self._error = ""
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            if side is None:
                self._frames.clear()
            else:
                self._frames.pop(side, None)
            self._error = str(exc)

    def combine(
        self,
        raw_frames: dict[HandSide, TeleopFrame],
        device_ids: dict[HandSide, int],
    ) -> dict[HandSide, TeleopFrame]:
        # Raw sequence is a reader counter; hand sequence is device microseconds.
        # Never infer correspondence from equality across those domains.
        with self._lock:
            now_s = time.monotonic()
            combined = {}
            failures = []
            for side, raw in raw_frames.items():
                hand = None if self._closed or self._fatal_error else self._frames.get(side)
                if hand is not None and (
                    not raw.connected
                    or raw.side is not side
                    or hand.device_id is None
                    or hand.device_id != device_ids.get(side)
                    or hand.device_id != raw.raw_device_id
                    or not 0 <= now_s - raw.receipt_time_s <= _HAND_TIMEOUT_S
                    or not 0 <= now_s - hand.receipt_time_s <= _HAND_TIMEOUT_S
                    or abs(hand.receipt_time_s - raw.receipt_time_s) > _HAND_RAW_SKEW_S
                ):
                    hand = None
                    failures.append(
                        f"official {side.value} hand has no matching fresh, valid raw "
                        "glove sample within the receipt-skew bound"
                    )
                # Preserve the raw identity and timestamps when attaching the
                # independently solved hand; neither stream refreshes the other.
                combined[side] = replace(raw, hand=hand)
            self._join_error = "; ".join(failures)
            return combined


DEFAULT_RATE_HZ = 100.0
RATE_CONFIG_KEY = "publish_rate_hz"


def _default_config_path() -> Path:
    """Find the editable workspace config, falling back to the installed share."""
    workspace_config = (
        Path(__file__).resolve().parents[3]
        / "src"
        / "leap_teleop"
        / "config"
        / "rokoko_input"
        / "runtime.yaml"
    )
    if workspace_config.is_file():
        return workspace_config
    from ament_index_python.packages import get_package_share_directory

    return (
        Path(get_package_share_directory("leap_teleop"))
        / "config"
        / "rokoko_input"
        / "runtime.yaml"
    )


def _configured_rate(path: Path) -> float:
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"cannot read config {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("config must be a YAML mapping")
    unknown = set(payload) - {RATE_CONFIG_KEY}
    if unknown:
        raise ValueError(f"unknown config key(s): {', '.join(sorted(map(str, unknown)))}")
    rate_hz = payload.get(RATE_CONFIG_KEY, DEFAULT_RATE_HZ)
    if isinstance(rate_hz, bool) or not isinstance(rate_hz, (int, float)):
        raise ValueError(f"{RATE_CONFIG_KEY} must be a number")
    rate_hz = float(rate_hz)
    if not math.isfinite(rate_hz) or not 1 <= rate_hz <= 500:
        raise ValueError(f"{RATE_CONFIG_KEY} must be finite and in [1, 500]")
    return rate_hz


def _pose(position, orientation=(0.0, 0.0, 0.0, 1.0)) -> Pose:
    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = map(float, position)
    pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = (
        map(float, orientation)
    )
    return pose


class RokokoNode(Node):
    def __init__(
        self, args: argparse.Namespace, *, raw_source_factory=LiveTeleopSource,
    ) -> None:
        """Allow an in-memory raw factory for motor-free ROS diagnostics."""
        super().__init__("rokoko_input")
        self.source = None
        self.official_hands = None
        self._closed = False
        try:
            self._configure(args, raw_source_factory)
        except BaseException as exc:
            try:
                self.close()
            except BaseException as cleanup_exc:
                exc.add_note(f"input startup cleanup also failed: {cleanup_exc}")
            raise

    def _configure(self, args: argparse.Namespace, raw_source_factory) -> None:
        self.declare_parameter("topic_prefix", args.topic_prefix)
        self.prefix = str(self.get_parameter("topic_prefix").value)
        self.publisher_id = uuid.uuid4().hex
        self.started_s = time.monotonic()
        self.duration_s = args.duration_s
        self.finished = False
        self.error = ""
        self.previous = {}
        self.latest_frames = {}
        self.publishers_by_side = {
            side: self.create_publisher(
                String, topic_name(self.prefix, side), observation_qos()
            )
            for side in HandSide
        }
        self.landmarks = {
            side: self.create_publisher(
                PoseArray, topic_name(self.prefix, side, "landmarks"), observation_qos()
            )
            for side in HandSide
        }
        self.diagnostics = self.create_publisher(DiagnosticArray, "/diagnostics", 10)
        self.official_hands = OfficialHands(self, args.official_hand_topic)
        self.source = raw_source_factory(args.rgmp_host, args.rgmp_port)
        self.source.start()
        self.create_timer(1.0 / args.rate_hz, self._tick)
        self.create_timer(1.0, self._diagnostics)
        self.get_logger().info(
            f"official ROS hands + raw RGMP validity: publishing /{self.prefix}/left|right/observation"
        )

    def _tick(self) -> None:
        if self.finished:
            return
        if self.duration_s and time.monotonic() - self.started_s >= self.duration_s:
            self.finished = True
            return
        try:
            if self.source.fatal_error:
                raise RuntimeError(self.source.fatal_error)
            frames = self.source.latest()
            self.error = self.source.error
            if self.official_hands.fatal_error:
                raise RuntimeError(self.official_hands.fatal_error)
            frames = self.official_hands.combine(frames, self.source.device_ids)
            self.error = self.official_hands.error or self.error
            now_s, unix_ns = time.monotonic(), time.time_ns()
            for side, frame in frames.items():
                signature = (
                    frame.sequence,
                    frame.hand.sequence if frame.hand else None,
                    frame.connected,
                )
                self.latest_frames[side] = frame
                if self.previous.get(side) == signature:
                    continue
                self.previous[side] = signature
                message = String()
                message.data = encode_observation(
                    frame,
                    publisher_id=self.publisher_id,
                    now_s=now_s,
                    unix_ns=unix_ns,
                    simulation_only=False,
                )
                self.publishers_by_side[side].publish(message)
                self._visualization(frame)
        except (OSError, ValueError, RuntimeError, TypeError, KeyError) as exc:
            self.error = str(exc)
            self.get_logger().error(self.error)
            self.finished = True

    def _visualization(self, frame: TeleopFrame) -> None:
        if frame.hand is not None:
            message = PoseArray()
            age = max(0.0, time.monotonic() - frame.hand.receipt_time_s)
            stamp = self.get_clock().now().nanoseconds - int(age * 1e9)
            message.header.stamp.sec, message.header.stamp.nanosec = divmod(
                stamp, 1_000_000_000
            )
            suffix = "openxr_ros"
            message.header.frame_id = f"rokoko_{frame.side.value}_{suffix}"
            message.poses = [_pose(point) for point in frame.hand.points_m]
            if frame.hand.wrist_orientation_xyzw is not None:
                message.poses[0] = _pose(
                    frame.hand.points_m[0], frame.hand.wrist_orientation_xyzw
                )
            self.landmarks[frame.side].publish(message)

    def _diagnostics(self) -> None:
        message = DiagnosticArray()
        message.header.stamp = self.get_clock().now().to_msg()
        now = time.monotonic()
        for side in HandSide:
            frame = self.latest_frames.get(side)
            status = DiagnosticStatus()
            status.name = f"rokoko/{side.value}"
            status.hardware_id = (
                str(frame.hand.device_id) if frame and frame.hand else "unknown"
            )
            fresh = bool(
                frame
                and frame.connected
                and frame.hand
                and 0 <= now - frame.hand.receipt_time_s <= 0.15
            )
            status.level = DiagnosticStatus.OK if fresh else DiagnosticStatus.WARN
            status.message = self.error or (
                "receiving" if fresh else "waiting or stale"
            )
            status.values = [KeyValue(key="simulation_only", value="False")]
            if frame:
                status.values += [
                    KeyValue(key="source_age_s", value=str(now - frame.receipt_time_s)),
                    KeyValue(
                        key="hand_age_s",
                        value=str(now - frame.hand.receipt_time_s)
                        if frame.hand
                        else "missing",
                    ),
                ]
            message.status.append(status)
        self.diagnostics.publish(message)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self.source is not None:
                self.source.close()
        finally:
            try:
                if self.official_hands is not None:
                    self.official_hands.close()
            finally:
                self.destroy_node()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rgmp-host", default="127.0.0.1")
    parser.add_argument("--rgmp-port", type=int, default=12276)
    parser.add_argument("--official-hand-topic", default="/rkk_hand_bridge/hand/joints")
    parser.add_argument("--topic-prefix", default="rokoko")
    parser.add_argument(
        "--config",
        type=Path,
        help="runtime YAML config (default: workspace config or installed package config)",
    )
    parser.add_argument(
        "--rate-hz",
        type=float,
        help="publish loop rate in Hz; overrides the config (1–500)",
    )
    parser.add_argument("--duration-s", type=float, default=0.0)
    args = parser.parse_args(argv)
    config_path = args.config or _default_config_path()
    try:
        configured_rate_hz = _configured_rate(config_path)
    except ValueError as exc:
        parser.error(str(exc))
    args.rate_hz = configured_rate_hz if args.rate_hz is None else args.rate_hz
    if not math.isfinite(args.rate_hz) or not 1 <= args.rate_hz <= 500:
        parser.error("--rate-hz must be in [1, 500]")
    if not math.isfinite(args.duration_s) or args.duration_s < 0:
        parser.error("--duration-s must be finite and non-negative")
    node = RokokoNode(args)
    try:
        while rclpy.ok() and not node.finished:
            rclpy.spin_once(node, timeout_sec=0.1)
        return 1 if node.error and node.finished else 0
    finally:
        node.close()
