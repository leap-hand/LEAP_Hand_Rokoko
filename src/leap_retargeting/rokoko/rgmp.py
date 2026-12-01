from __future__ import annotations

import enum
import json
import math
import re
import struct
from dataclasses import dataclass
from typing import Any, Mapping


class RgmpError(ValueError):
    """Base class for malformed or inconsistent RGMP input."""


class FrameTooLargeError(RgmpError):
    """A declared frame or buffered input exceeds the configured bound."""


class FrameType(enum.IntEnum):
    DEFINITION = 1
    DATA = 2
    DISCONNECT = 3


_BASE_TYPES: dict[str, tuple[str, int]] = {
    "INT32": ("i", 4),
    "UINT32": ("I", 4),
    "INT64": ("q", 8),
    "UINT64": ("Q", 8),
    "FLOAT": ("f", 4),
    "DOUBLE": ("d", 8),
}
_DATA_TYPE_RE = re.compile(
    r"^(INT32|UINT32|INT64|UINT64|FLOAT|DOUBLE)"
    r"(?:\[(\d+)(?:,\s*(\d+))?\])?$"
)


@dataclass(frozen=True)
class DataType:
    name: str
    base: str
    count: int
    byte_size: int
    struct_format: str

    @classmethod
    def parse(cls, value: str) -> "DataType":
        if not isinstance(value, str):
            raise RgmpError("data_type must be a string")
        match = _DATA_TYPE_RE.fullmatch(value.strip())
        if match is None:
            raise RgmpError(f"unsupported RGMP data_type: {value!r}")
        base = match.group(1)
        first = int(match.group(2) or 1)
        second = int(match.group(3) or 1)
        if first < 1 or second < 1:
            raise RgmpError(f"data_type dimensions must be positive: {value!r}")
        count = first * second
        fmt, scalar_size = _BASE_TYPES[base]
        return cls(value.strip(), base, count, count * scalar_size, "<" + fmt * count)


@dataclass(frozen=True)
class StreamSpec:
    offset: int
    data_type: DataType
    measure_type: str
    target_frame: str
    reference_frame: str | None = None
    custom_label: str | None = None
    bit_mapping: Mapping[str, str] | None = None


@dataclass(frozen=True)
class GroupLayout:
    group_id: int
    name: str
    expected_rate_hz: float
    streams: tuple[StreamSpec, ...]
    payload_size: int


@dataclass(frozen=True)
class StreamDefinition:
    protocol_name: str
    protocol_version: str
    device_id: int
    device_type: str
    timestamp_epoch: str
    device_info: Mapping[str, Any]
    static_data: tuple[Mapping[str, Any], ...]
    groups: tuple[GroupLayout, ...]

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "StreamDefinition":
        if not isinstance(raw, Mapping):
            raise RgmpError("stream definition must be a JSON object")
        device_id = _uint32(raw.get("device_id"), "device_id")
        device_type = raw.get("device_type")
        if not isinstance(device_type, str) or not device_type.strip():
            raise RgmpError("device_type must be a non-empty string")
        protocol_name = raw.get("protocol_name", "")
        protocol_version = raw.get("protocol_version", "")
        timestamp_epoch = raw.get("timestamp_epoch", "")
        if not all(
            isinstance(v, str)
            for v in (protocol_name, protocol_version, timestamp_epoch)
        ):
            raise RgmpError("protocol fields must be strings")
        device_info = raw.get("device_info") or {}
        if not isinstance(device_info, Mapping):
            raise RgmpError("device_info must be an object")
        static_data = raw.get("static_data") or []
        if not isinstance(static_data, list) or not all(
            isinstance(x, Mapping) for x in static_data
        ):
            raise RgmpError("static_data must be an array of objects")
        raw_groups = raw.get("groups")
        if not isinstance(raw_groups, list):
            raise RgmpError("groups must be an array")

        groups: list[GroupLayout] = []
        for group_id, raw_group in enumerate(raw_groups):
            if not isinstance(raw_group, Mapping):
                raise RgmpError(f"group {group_id} must be an object")
            name = raw_group.get("name", "")
            rate = raw_group.get("expected_rate_hz", 0.0)
            raw_streams = raw_group.get("streams")
            if (
                not isinstance(name, str)
                or not isinstance(rate, (int, float))
                or not math.isfinite(rate)
            ):
                raise RgmpError(f"invalid metadata for group {group_id}")
            if rate < 0:
                raise RgmpError(f"negative expected rate for group {group_id}")
            if not isinstance(raw_streams, list):
                raise RgmpError(f"streams for group {group_id} must be an array")

            offset = 0
            streams: list[StreamSpec] = []
            for stream_index, entry in enumerate(raw_streams):
                if not isinstance(entry, Mapping):
                    raise RgmpError(
                        f"stream {group_id}:{stream_index} must be an object"
                    )
                data_type = DataType.parse(entry.get("data_type"))
                measure = entry.get("measure_type")
                target = entry.get("target_frame")
                reference = entry.get("reference_frame")
                label = entry.get("custom_label")
                bits = entry.get("bit_mapping")
                if not isinstance(measure, str) or not measure:
                    raise RgmpError(
                        f"stream {group_id}:{stream_index} has invalid measure_type"
                    )
                if not isinstance(target, str) or not target:
                    raise RgmpError(
                        f"stream {group_id}:{stream_index} has invalid target_frame"
                    )
                if reference is not None and not isinstance(reference, str):
                    raise RgmpError(
                        f"stream {group_id}:{stream_index} has invalid reference_frame"
                    )
                if label is not None and not isinstance(label, str):
                    raise RgmpError(
                        f"stream {group_id}:{stream_index} has invalid custom_label"
                    )
                if bits is not None and not isinstance(bits, Mapping):
                    raise RgmpError(
                        f"stream {group_id}:{stream_index} has invalid bit_mapping"
                    )
                streams.append(
                    StreamSpec(
                        offset, data_type, measure, target, reference, label, bits
                    )
                )
                offset += data_type.byte_size
            groups.append(
                GroupLayout(group_id, name, float(rate), tuple(streams), offset)
            )

        return cls(
            protocol_name,
            protocol_version,
            device_id,
            device_type,
            timestamp_epoch,
            dict(device_info),
            tuple(dict(x) for x in static_data),
            tuple(groups),
        )


@dataclass(frozen=True)
class DecodedStream:
    spec: StreamSpec
    values: tuple[int | float, ...]


@dataclass(frozen=True)
class DefinitionFrame:
    definition: StreamDefinition


@dataclass(frozen=True)
class DataFrame:
    device_id: int
    group_id: int
    timestamp_us: int
    streams: tuple[DecodedStream, ...]


@dataclass(frozen=True)
class DisconnectFrame:
    device_id: int


RgmpFrame = DefinitionFrame | DataFrame | DisconnectFrame


class RgmpDecoder:
    """Incrementally decode a bounded TCP byte stream.

    Definitions are retained per session so data payloads can be decoded.  A
    new definition for an existing ID begins a new session and resets timestamp
    continuity.  Unknown length-delimited frame types are consumed and ignored.
    """

    OUTER_HEADER_SIZE = 8
    DATA_HEADER_SIZE = 16

    def __init__(
        self, max_payload_bytes: int = 1_048_576, max_buffer_bytes: int | None = None
    ):
        if max_payload_bytes < self.DATA_HEADER_SIZE:
            raise ValueError("max_payload_bytes is too small")
        self.max_payload_bytes = int(max_payload_bytes)
        self.max_buffer_bytes = int(max_buffer_bytes or max_payload_bytes * 2 + 16)
        if self.max_buffer_bytes < max_payload_bytes + self.OUTER_HEADER_SIZE:
            raise ValueError("max_buffer_bytes must hold one maximum-size frame")
        self._buffer = bytearray()
        self._definitions: dict[int, StreamDefinition] = {}
        self._last_timestamps: dict[tuple[int, int], int] = {}

    @property
    def definitions(self) -> Mapping[int, StreamDefinition]:
        return dict(self._definitions)

    def reset(self) -> None:
        self._buffer.clear()
        self._definitions.clear()
        self._last_timestamps.clear()

    def feed(self, data: bytes | bytearray | memoryview) -> list[RgmpFrame]:
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError("RGMP input must be bytes-like")
        if len(self._buffer) + len(data) > self.max_buffer_bytes:
            self.reset()
            raise FrameTooLargeError("buffered RGMP input exceeds configured bound")
        self._buffer.extend(data)
        frames: list[RgmpFrame] = []
        while len(self._buffer) >= self.OUTER_HEADER_SIZE:
            prefix, payload_length = struct.unpack_from("<II", self._buffer)
            if payload_length > self.max_payload_bytes:
                self.reset()
                raise FrameTooLargeError(
                    f"declared RGMP payload {payload_length} exceeds {self.max_payload_bytes} bytes"
                )
            frame_size = self.OUTER_HEADER_SIZE + payload_length
            if len(self._buffer) < frame_size:
                break
            payload = bytes(self._buffer[self.OUTER_HEADER_SIZE : frame_size])
            del self._buffer[:frame_size]
            frame = self._decode(prefix, payload)
            if frame is not None:
                frames.append(frame)
        return frames

    def _decode(self, prefix: int, payload: bytes) -> RgmpFrame | None:
        if prefix == FrameType.DEFINITION:
            try:
                raw = json.loads(payload.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise RgmpError("invalid UTF-8 JSON definition frame") from exc
            definition = StreamDefinition.from_mapping(raw)
            self._definitions[definition.device_id] = definition
            self._clear_timestamps(definition.device_id)
            return DefinitionFrame(definition)

        if prefix == FrameType.DATA:
            if len(payload) < self.DATA_HEADER_SIZE:
                raise RgmpError("data frame is shorter than its 16-byte header")
            device_id, group_id, timestamp_us = struct.unpack_from("<IIQ", payload)
            definition = self._definitions.get(device_id)
            if definition is None:
                raise RgmpError(f"data frame references undefined device {device_id}")
            if group_id >= len(definition.groups):
                raise RgmpError(f"data frame references undefined group {group_id}")
            group = definition.groups[group_id]
            values_payload = payload[self.DATA_HEADER_SIZE :]
            if len(values_payload) != group.payload_size:
                raise RgmpError(
                    f"group {group_id} payload has {len(values_payload)} bytes; "
                    f"expected {group.payload_size}"
                )
            key = (device_id, group_id)
            previous = self._last_timestamps.get(key)
            if previous is not None and timestamp_us <= previous:
                raise RgmpError(
                    f"non-monotonic timestamp for device {device_id}, group {group_id}: "
                    f"{timestamp_us} <= {previous}"
                )
            self._last_timestamps[key] = timestamp_us
            decoded_streams: list[DecodedStream] = []
            for spec in group.streams:
                values = tuple(
                    struct.unpack_from(
                        spec.data_type.struct_format, values_payload, spec.offset
                    )
                )
                if spec.data_type.base in {"FLOAT", "DOUBLE"} and not all(
                    math.isfinite(value) for value in values
                ):
                    raise RgmpError(
                        f"non-finite {spec.data_type.base} value in "
                        f"{spec.measure_type}:{spec.target_frame}"
                    )
                decoded_streams.append(DecodedStream(spec, values))
            streams = tuple(decoded_streams)
            return DataFrame(device_id, group_id, timestamp_us, streams)

        if prefix == FrameType.DISCONNECT:
            if len(payload) != 4:
                raise RgmpError("disconnect payload must be exactly four bytes")
            (device_id,) = struct.unpack("<I", payload)
            self._definitions.pop(device_id, None)
            self._clear_timestamps(device_id)
            return DisconnectFrame(device_id)

        return None

    def _clear_timestamps(self, device_id: int) -> None:
        for key in tuple(self._last_timestamps):
            if key[0] == device_id:
                del self._last_timestamps[key]


def _uint32(value: Any, field_name: str) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not 0 <= value <= 0xFFFFFFFF
    ):
        raise RgmpError(f"{field_name} must be an unsigned 32-bit integer")
    return value
