from __future__ import annotations

import json
import math
import threading
import time
from dataclasses import dataclass, replace

import numpy as np
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String

from ..contracts import KeypointFrame
from ..rokoko.smartglove import HandSide
from ..rokoko.teleop_input import TeleopFrame

MAX_MESSAGE_BYTES = 32768
PROTOCOL = "leap_ros_observation"
VERSION = 2
MAX_TRANSIT_S = 0.15
FUTURE_TOLERANCE_S = 0.02


def _age(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("observation age must be numeric")
    result = float(value)
    if not math.isfinite(result) or not 0 <= result <= 3600:
        raise ValueError("observation age is outside [0, 3600] seconds")
    return result


def encode_observation(
    frame: TeleopFrame,
    *,
    publisher_id: str,
    now_s: float,
    unix_ns: int,
    simulation_only: bool,
) -> str:
    hand = frame.hand
    payload = {
        "protocol": PROTOCOL,
        "version": VERSION,
        "publisher_id": publisher_id,
        "published_unix_ns": unix_ns,
        "simulation_only": simulation_only,
        "side": frame.side.value,
        "sequence": frame.sequence,
        "age_s": max(0.0, now_s - frame.receipt_time_s),
        "connected": frame.connected,
        "raw_device_id": frame.raw_device_id,
        "hand": None
        if hand is None
        else {
            "sequence": hand.sequence,
            "age_s": max(0.0, now_s - hand.receipt_time_s),
            "device_id": hand.device_id,
            "points_m": hand.points_m.tolist(),
            "wrist_orientation_xyzw": (
                None
                if hand.wrist_orientation_xyzw is None
                else hand.wrist_orientation_xyzw.tolist()
            ),
        },
    }
    return json.dumps(payload, allow_nan=False, separators=(",", ":"))


@dataclass(frozen=True)
class Observation:
    frame: TeleopFrame
    publisher_id: str
    published_unix_ns: int
    simulation_only: bool


def decode_observation(
    data: str,
    *,
    now_s: float,
    unix_ns: int,
    allow_simulated: bool,
) -> Observation:
    if len(data.encode("utf-8")) > MAX_MESSAGE_BYTES:
        raise ValueError("observation exceeds size bound")
    raw = json.loads(data)
    if not isinstance(raw, dict) or raw.get("protocol") != PROTOCOL:
        raise ValueError("unknown ROS observation protocol")
    if type(raw.get("version")) is not int or raw["version"] != VERSION:
        raise ValueError("unsupported ROS observation version")
    publisher_id = raw.get("publisher_id")
    if not isinstance(publisher_id, str) or not 1 <= len(publisher_id) <= 64:
        raise ValueError("invalid publisher identity")
    simulated = raw.get("simulation_only")
    if type(simulated) is not bool or (simulated and not allow_simulated):
        raise ValueError("simulated/replayed observations are forbidden for hardware")
    stamp = raw.get("published_unix_ns")
    if type(stamp) is not int or stamp <= 0:
        raise ValueError("invalid publication timestamp")
    transit = (unix_ns - stamp) / 1e9
    if not -FUTURE_TOLERANCE_S <= transit <= MAX_TRANSIT_S:
        raise ValueError("DDS observation is stale or host clocks are not synchronized")
    transit = max(0.0, transit)
    side = HandSide.parse(raw["side"])
    hand_raw = raw.get("hand")
    hand = None
    if hand_raw is not None:
        if not isinstance(hand_raw, dict):
            raise ValueError("hand must be an object or null")
        hand = KeypointFrame(
            side=side,
            receipt_time_s=now_s - _age(hand_raw["age_s"]) - transit,
            sequence=hand_raw["sequence"],
            points_m=np.asarray(hand_raw["points_m"], dtype=float),
            device_id=hand_raw["device_id"],
            wrist_orientation_xyzw=hand_raw.get("wrist_orientation_xyzw"),
        )
    frame = TeleopFrame(
        side=side,
        sequence=raw["sequence"],
        receipt_time_s=now_s - _age(raw["age_s"]) - transit,
        hand=hand,
        raw_device_id=raw.get("raw_device_id"),
        connected=raw["connected"],
    )
    return Observation(frame, publisher_id, stamp, simulated)


def observation_qos() -> QoSProfile:
    return QoSProfile(
        history=HistoryPolicy.KEEP_LAST,
        depth=1,
        reliability=ReliabilityPolicy.BEST_EFFORT,
        durability=DurabilityPolicy.VOLATILE,
    )


def topic_name(prefix: str, side: HandSide, suffix: str = "observation") -> str:
    return f"/{prefix.strip('/')}/{side.value}/{suffix}"


class RosObservationSource:
    """A ROS node and reader thread; never opens an SDK or serial connection.

    Repeated source sequences retain their original receipt time. Fresh DDS
    delivery cannot refresh an old source sample. Invalid packets immediately
    clear that side, and the existing consumers enforce their own timeouts.
    """

    def __init__(
        self,
        node_name: str,
        topic_prefix: str = "rokoko",
        *,
        allow_simulated: bool = True,
        device_ids: dict[HandSide, int] | None = None,
    ) -> None:
        self._owns_context = not rclpy.ok()
        if self._owns_context:
            rclpy.init()
        self.node = Node(node_name)
        self.node.declare_parameter("topic_prefix", topic_prefix)
        self.prefix = str(self.node.get_parameter("topic_prefix").value)
        self._allow_simulated = allow_simulated
        self._device_ids = dict(device_ids or {})
        self._frames: dict[HandSide, TeleopFrame] = {}
        self._published: dict[HandSide, tuple[str, int]] = {}
        self._unexpected: dict[HandSide, set[int]] = {}
        self._lock = threading.Lock()
        self._error = ""
        self._fatal_error = ""
        self._closed = False
        self._thread: threading.Thread | None = None
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self.node)
        self._topics = {}
        for side in HandSide:
            subscription = self.node.create_subscription(
                String,
                topic_name(self.prefix, side),
                lambda msg, side=side: self._receive(side, msg),
                observation_qos(),
            )
            self._topics[side] = subscription.topic_name

    @property
    def error(self) -> str:
        with self._lock:
            return self._error

    @property
    def fatal_error(self) -> str:
        with self._lock:
            return self._fatal_error

    def _receive(self, side: HandSide, message: String) -> None:
        try:
            if self.node.count_publishers(self._topics[side]) > 1:
                raise ValueError("multiple publishers own the same glove topic")
            obs = decode_observation(
                message.data,
                now_s=time.monotonic(),
                unix_ns=time.time_ns(),
                allow_simulated=self._allow_simulated,
            )
            frame = obs.frame
            if frame.side is not side:
                raise ValueError("topic hand and observation side differ")
            with self._lock:
                if self._fatal_error:
                    return
                expected = self._device_ids.get(side)
                if frame.hand is not None and expected is not None:
                    received = frame.hand.device_id
                    if received != expected:
                        if received is not None:
                            self._unexpected.setdefault(side, set()).add(received)
                        raise ValueError(
                            f"{side.value} glove ID {received} != {expected}"
                        )
                prior_stamp = self._published.get(side)
                if prior_stamp is not None and prior_stamp[0] != obs.publisher_id:
                    self._fatal_error = (
                        "ROS input publisher restarted; restart consumer to re-home"
                    )
                    self._frames.clear()
                    return
                if prior_stamp is not None and obs.published_unix_ns <= prior_stamp[1]:
                    return
                old = self._frames.get(side)
                if (
                    old is not None
                    and prior_stamp
                    and prior_stamp[0] == obs.publisher_id
                ):
                    if frame.sequence < old.sequence:
                        raise ValueError("source wrist sequence went backwards")
                    if frame.sequence == old.sequence:
                        frame = replace(
                            frame,
                            receipt_time_s=min(
                                old.receipt_time_s, frame.receipt_time_s
                            ),
                        )
                    if old.hand is not None and frame.hand is not None:
                        if frame.hand.sequence < old.hand.sequence:
                            raise ValueError("source hand sequence went backwards")
                        if frame.hand.sequence == old.hand.sequence:
                            frame = replace(
                                frame,
                                hand=replace(
                                    frame.hand,
                                    receipt_time_s=min(
                                        old.hand.receipt_time_s,
                                        frame.hand.receipt_time_s,
                                    ),
                                ),
                            )
                self._frames[side] = frame
                self._published[side] = (obs.publisher_id, obs.published_unix_ns)
                self._error = ""
        except (ValueError, TypeError, KeyError) as exc:
            with self._lock:
                self._frames.pop(side, None)
                self._error = f"{side.value}: {exc}"

    def start(self) -> None:
        if self._closed or self._thread is not None:
            raise RuntimeError("ROS source is single-use")
        self._thread = threading.Thread(
            target=self._spin, daemon=True, name="leap-ros-reader"
        )
        self._thread.start()

    def _spin(self) -> None:
        try:
            self._executor.spin()
        except Exception as exc:
            if not self._closed:
                with self._lock:
                    self._fatal_error = str(exc)
                    self._frames.clear()

    def latest(self, **_kwargs) -> dict[HandSide, TeleopFrame]:
        with self._lock:
            if self._fatal_error:
                raise RuntimeError(self._fatal_error)
            return dict(self._frames)

    def hand_frames(self, now_s: float) -> dict[HandSide, KeypointFrame]:
        return {
            side: frame.hand
            for side, frame in self.latest().items()
            if frame.connected
            and frame.hand is not None
            and 0 <= now_s - frame.hand.receipt_time_s <= 0.15
        }

    def unexpected_device_ids(self) -> dict[HandSide, set[int]]:
        with self._lock:
            return {side: set(ids) for side, ids in self._unexpected.items()}

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._executor.shutdown(timeout_sec=2.0)
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self.node.destroy_node()
        if self._owns_context and rclpy.ok():
            rclpy.shutdown()
