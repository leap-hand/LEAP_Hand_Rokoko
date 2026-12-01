from __future__ import annotations

import enum
import re
from dataclasses import dataclass, field
from typing import Mapping

import numpy as np

from .rgmp import DataFrame, DecodedStream, StreamDefinition


class GloveDataError(ValueError):
    """A stream definition or sample cannot safely represent a glove."""


class HandSide(str, enum.Enum):
    LEFT = "left"
    RIGHT = "right"

    @classmethod
    def parse(cls, value: "HandSide | str") -> "HandSide":
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            try:
                return cls(value.strip().lower())
            except ValueError:
                pass
        raise GloveDataError(f"invalid hand side: {value!r}")


class SensorId(enum.IntEnum):
    THUMB = 0
    INDEX = 1
    MIDDLE = 2
    RING = 3
    LITTLE = 4
    HUB = 6


FINGER_SENSORS = (
    SensorId.THUMB,
    SensorId.INDEX,
    SensorId.MIDDLE,
    SensorId.RING,
    SensorId.LITTLE,
)
REQUIRED_POSE_SENSORS = (*FINGER_SENSORS, SensorId.HUB)


@dataclass(frozen=True)
class GloveDescriptor:
    device_id: int
    side: HandSide
    sensor_group_id: int
    sensor_ids: tuple[SensorId, ...]


@dataclass(frozen=True)
class GloveSample:
    device_id: int
    side: HandSide
    timestamp_us: int
    orientations: dict[SensorId, np.ndarray]
    positions: dict[SensorId, np.ndarray]
    flags: dict[SensorId, int]
    flag_mappings: dict[SensorId, Mapping[str, str]] = field(default_factory=dict)

    def require_pose(self, sensor: SensorId) -> tuple[np.ndarray, np.ndarray | None]:
        orientation = self.orientations.get(sensor)
        if orientation is None:
            raise GloveDataError(f"sample is missing {sensor.name.lower()} orientation")
        return orientation, self.positions.get(sensor)


def resolve_sensor_id(
    target_frame: str, reference_frame: str | None = None
) -> SensorId | None:
    """Resolve native RGMP v2 names and conservative Smartglove-I aliases."""
    target = _canonical_frame(target_frame)
    for name, sensor in (
        ("thumb", SensorId.THUMB),
        ("index", SensorId.INDEX),
        ("middle", SensorId.MIDDLE),
        ("ring", SensorId.RING),
        ("little", SensorId.LITTLE),
    ):
        if target in {name, f"{name}_finger", f"{name}_finger_sensor"}:
            return sensor
    if target in {"hub", "glove_hub"}:
        return SensorId.HUB
    return None


def describe_glove(
    definition: StreamDefinition,
    expected_side: HandSide | str | None = None,
) -> GloveDescriptor:
    if "smartglove" not in definition.device_type.lower():
        raise GloveDataError(f"device {definition.device_id} is not a Smartglove")
    side = _definition_side(definition)
    if expected_side is not None and side is not HandSide.parse(expected_side):
        raise GloveDataError(
            f"device {definition.device_id} is {side.value}, expected {HandSide.parse(expected_side).value}"
        )

    candidates: list[tuple[int, set[SensorId]]] = []
    for group in definition.groups:
        sensors = {
            sensor
            for stream in group.streams
            if stream.measure_type in {"ORIENTATION", "TRANSFORM"}
            if (
                sensor := resolve_sensor_id(stream.target_frame, stream.reference_frame)
            )
            is not None
        }
        candidates.append((group.group_id, sensors))
    if not candidates:
        raise GloveDataError("Smartglove definition contains no groups")
    group_id, sensors = max(candidates, key=lambda item: len(item[1]))
    missing = set(REQUIRED_POSE_SENSORS) - sensors
    if missing:
        names = ", ".join(sorted(sensor.name.lower() for sensor in missing))
        raise GloveDataError(
            f"Smartglove definition is missing required pose sensors: {names}"
        )
    return GloveDescriptor(definition.device_id, side, group_id, tuple(sorted(sensors)))


def sample_glove(frame: DataFrame, descriptor: GloveDescriptor) -> GloveSample:
    if frame.device_id != descriptor.device_id:
        raise GloveDataError(
            f"frame device {frame.device_id} does not match descriptor {descriptor.device_id}"
        )
    if frame.group_id != descriptor.sensor_group_id:
        raise GloveDataError(
            f"frame group {frame.group_id} does not match sensor group {descriptor.sensor_group_id}"
        )

    orientations: dict[SensorId, np.ndarray] = {}
    positions: dict[SensorId, np.ndarray] = {}
    flags: dict[SensorId, int] = {}
    flag_mappings: dict[SensorId, Mapping[str, str]] = {}
    for decoded in frame.streams:
        sensor = resolve_sensor_id(
            decoded.spec.target_frame, decoded.spec.reference_frame
        )
        if sensor is None:
            continue
        measure = decoded.spec.measure_type
        values = decoded.values
        if measure == "STATUS_FLAGS" and values:
            flags[sensor] = int(values[0])
            flag_mappings[sensor] = dict(decoded.spec.bit_mapping or {})
        elif measure == "ORIENTATION" and len(values) == 4:
            orientations[sensor] = _unit_quaternion(values, decoded)
        elif measure == "TRANSFORM" and len(values) == 7:
            position = np.asarray(values[:3], dtype=np.float64)
            if not np.all(np.isfinite(position)):
                raise GloveDataError(f"non-finite position for {sensor.name.lower()}")
            positions[sensor] = position
            orientations[sensor] = _unit_quaternion(values[3:], decoded)

    for sensor in REQUIRED_POSE_SENSORS:
        if sensor not in orientations:
            raise GloveDataError(f"sample is missing {sensor.name.lower()} orientation")
        if sensor is not SensorId.HUB and sensor not in positions:
            raise GloveDataError(f"sample is missing {sensor.name.lower()} position")
        if sensor in flags and not sensor_data_valid(
            flags[sensor], flag_mappings.get(sensor)
        ):
            raise GloveDataError(f"{sensor.name.lower()} reports invalid sensor data")

    return GloveSample(
        frame.device_id,
        descriptor.side,
        frame.timestamp_us,
        orientations,
        positions,
        flags,
        flag_mappings,
    )


def sensor_data_valid(flags: int, bit_mapping: Mapping[str, str] | None = None) -> bool:
    """Honor named validity flags, with legacy bit 0 when no name is supplied."""
    bit = mapped_status_bit(
        bit_mapping,
        names=("is_data_valid", "data_valid", "is_valid", "valid"),
        fallback=0,
    )
    return bool(int(flags) & (1 << bit))


def mapped_status_bit(
    bit_mapping: Mapping[str, str] | None, *, names: tuple[str, ...], fallback: int
) -> int:
    """Resolve RGMP bit labels without changing legacy definitions."""
    accepted = {_canonical_frame(name) for name in names}
    for raw_bit, raw_name in (bit_mapping or {}).items():
        if not isinstance(raw_name, str) or _canonical_frame(raw_name) not in accepted:
            continue
        try:
            bit = int(raw_bit)
        except (TypeError, ValueError):
            continue
        if 0 <= bit <= 63:
            return bit
    return fallback


def _definition_side(definition: StreamDefinition) -> HandSide:
    hand = definition.device_info.get("hand")
    legacy = definition.device_info.get("is_right_glove")
    if isinstance(hand, str):
        side = HandSide.parse(hand)
        if isinstance(legacy, bool) and (legacy is True) != (side is HandSide.RIGHT):
            raise GloveDataError(
                "definition contains contradictory handedness metadata"
            )
        return side
    if isinstance(legacy, bool):
        return HandSide.RIGHT if legacy else HandSide.LEFT
    raise GloveDataError("Smartglove definition does not declare handedness")


def _unit_quaternion(
    values: tuple[int | float, ...], decoded: DecodedStream
) -> np.ndarray:
    quat = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(quat)):
        raise GloveDataError(f"non-finite quaternion for {decoded.spec.target_frame}")
    norm = float(np.linalg.norm(quat))
    if norm < 1e-8:
        raise GloveDataError(f"zero quaternion for {decoded.spec.target_frame}")
    return quat / norm


def _canonical_frame(value: str) -> str:
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", value.strip().lower())).strip(
        "_"
    )
