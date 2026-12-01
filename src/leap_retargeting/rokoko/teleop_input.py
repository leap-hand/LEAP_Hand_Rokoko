from __future__ import annotations

import socket
import threading
import time
from dataclasses import dataclass, replace
from typing import Callable

import numpy as np

from ..contracts import KeypointFrame
from .rgmp import DataFrame, DefinitionFrame, DisconnectFrame, RgmpDecoder, RgmpError
from .smartglove import (
    GloveDataError,
    GloveDescriptor,
    HandSide,
    describe_glove,
    sample_glove,
)


@dataclass(frozen=True)
class TeleopFrame:
    """Validated raw input; official ROS hands are joined by the ROS node."""

    side: HandSide
    sequence: int
    receipt_time_s: float
    hand: KeypointFrame | None = None
    connected: bool = True
    raw_device_id: int | None = None

    def __post_init__(self) -> None:
        side = HandSide.parse(self.side)
        if isinstance(self.sequence, bool) or not isinstance(self.sequence, int) or self.sequence < 0:
            raise ValueError("sequence must be a non-negative integer")
        receipt = float(self.receipt_time_s)
        if self.raw_device_id is not None and (
            isinstance(self.raw_device_id, bool)
            or not isinstance(self.raw_device_id, int)
            or not 0 <= self.raw_device_id <= 0xFFFFFFFF
        ):
            raise ValueError("raw_device_id must be a uint32 or None")
        if not np.isfinite(receipt) or receipt < 0:
            raise ValueError("receipt_time_s must be finite and non-negative")
        if not isinstance(self.connected, bool):
            raise ValueError("connected must be a boolean")
        if self.hand is not None:
            if not isinstance(self.hand, KeypointFrame) or self.hand.side is not side:
                raise ValueError("hand must be a matching-side KeypointFrame")
            if self.raw_device_id is not None and self.hand.device_id != self.raw_device_id:
                raise ValueError("hand device must match the validated raw device")
        if not self.connected and self.hand is not None:
            raise ValueError("disconnected frames cannot contain hand input")
        object.__setattr__(self, "side", side)
        object.__setattr__(self, "receipt_time_s", receipt)


def _fresh(receipt: float, now: float, timeout: float) -> bool:
    return bool(np.isfinite(now) and 0.0 <= now - receipt <= timeout)


class LiveTeleopSource:
    """Read RGMP continuously and expose only fresh, validated raw glove state."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 12276,
        *,
        clock: Callable[[], float] = time.monotonic,
        stale_timeout_s: float = 0.15,
        reconnect_delay_s: float = 0.5,
    ) -> None:
        if not isinstance(host, str) or not host:
            raise ValueError("host must be a nonempty string")
        if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
            raise ValueError("port must be in 1..65535")
        if not np.isfinite(stale_timeout_s) or stale_timeout_s <= 0:
            raise ValueError("stale_timeout_s must be finite and positive")
        if not np.isfinite(reconnect_delay_s) or reconnect_delay_s < 0:
            raise ValueError("reconnect_delay_s must be finite and non-negative")
        self.host, self.port = host, port
        self.stale_timeout_s = float(stale_timeout_s)
        self._clock = clock
        self._reconnect_delay_s = float(reconnect_delay_s)
        self._condition = threading.Condition()
        self._stop = threading.Event()
        self._reader: threading.Thread | None = None
        self._socket: socket.socket | None = None
        self._closed = False
        self._connected = False
        self._error = ""
        self._fatal_error = ""
        self._sequence = 0
        self._descriptors: dict[int, GloveDescriptor] = {}
        self._owners: dict[HandSide, int] = {}
        self._valid_hand_devices: dict[HandSide, tuple[int, float]] = {}
        self._latest: dict[HandSide, TeleopFrame] = {}

    @property
    def error(self) -> str:
        with self._condition:
            return self._error

    @property
    def fatal_error(self) -> str:
        with self._condition:
            return self._fatal_error

    def _fatal(self, message: str) -> None:
        with self._condition:
            self._error = self._fatal_error = message
            self._stop.set()
            self._disconnect_locked()
            self._condition.notify_all()

    def start(self) -> None:
        with self._condition:
            if self._closed or self._reader is not None:
                raise RuntimeError("LiveTeleopSource is single-use and already started or closed")
            self._reader = threading.Thread(
                target=self._read_loop, name="rokoko-teleop-reader", daemon=True
            )
            self._reader.start()

    @property
    def device_ids(self) -> dict[HandSide, int]:
        """Fresh raw glove samples that passed sensor validation."""
        with self._condition:
            now = self._clock()
            return {
                side: device_id
                for side, (device_id, receipt) in self._valid_hand_devices.items()
                if _fresh(receipt, now, self.stale_timeout_s)
            }

    def latest(self) -> dict[HandSide, TeleopFrame]:
        with self._condition:
            return {
                side: replace(frame, hand=None)
                for side, frame in self._latest.items()
            }

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._stop.set()
            self._disconnect_locked()
            connection = self._socket
            self._condition.notify_all()
        if connection is not None:
            try:
                connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        if self._reader is not None and self._reader.ident is not None:
            self._reader.join(timeout=5.0)
            if self._reader.is_alive():
                raise RuntimeError("RGMP reader did not stop")

    def _disconnect_locked(self) -> None:
        self._connected = False
        self._descriptors.clear()
        self._owners.clear()
        self._valid_hand_devices.clear()
        for side, frame in tuple(self._latest.items()):
            self._latest[side] = replace(frame, connected=False, hand=None)

    def _invalidate_device_locked(self, device_id: int) -> None:
        descriptor = self._descriptors.pop(device_id, None)
        if descriptor is None:
            return
        side = descriptor.side
        self._owners.pop(side, None)
        self._valid_hand_devices.pop(side, None)
        if side in self._latest:
            self._latest[side] = replace(self._latest[side], hand=None, connected=False)

    def _accept(self, frame, receipt_time_s: float) -> None:
        with self._condition:
            if not self._connected or self._stop.is_set():
                return
            if isinstance(frame, DefinitionFrame):
                definition = frame.definition
                self._invalidate_device_locked(definition.device_id)
                if "smartglove" not in definition.device_type.lower():
                    return
                descriptor = describe_glove(definition)
                if descriptor.side in self._owners:
                    raise GloveDataError(f"multiple gloves claim the {descriptor.side.value} side")
                self._descriptors[descriptor.device_id] = descriptor
                self._owners[descriptor.side] = descriptor.device_id
                return
            if isinstance(frame, DisconnectFrame):
                self._invalidate_device_locked(frame.device_id)
                return
            if not isinstance(frame, DataFrame):
                raise TypeError("unsupported RGMP frame")
            descriptor = self._descriptors.get(frame.device_id)
            if descriptor is None or frame.group_id != descriptor.sensor_group_id:
                return
            self._sequence += 1
            side = descriptor.side
            try:
                sample = sample_glove(frame, descriptor)
            except GloveDataError as exc:
                self._valid_hand_devices.pop(side, None)
                self._latest[side] = TeleopFrame(side, self._sequence, receipt_time_s)
                self._error = f"{side.value} sample rejected: {exc}"
                return
            self._valid_hand_devices[side] = (sample.device_id, receipt_time_s)
            self._error = ""
            self._latest[side] = TeleopFrame(
                side, self._sequence, receipt_time_s, raw_device_id=sample.device_id
            )
            self._condition.notify_all()

    def _read_loop(self) -> None:
        while not self._stop.is_set():
            try:
                decoder = RgmpDecoder(max_payload_bytes=1_048_576)
                with socket.create_connection((self.host, self.port), timeout=0.5) as connection:
                    connection.settimeout(0.2)
                    with self._condition:
                        self._socket = connection
                        self._connected = True
                    while not self._stop.is_set():
                        try:
                            chunk = connection.recv(65_536)
                        except socket.timeout:
                            continue
                        receipt = self._clock()
                        if not chunk:
                            raise ConnectionError("RGMP connection closed")
                        for item in decoder.feed(chunk):
                            self._accept(item, receipt)
                        if len(decoder.definitions) > 64:
                            raise RgmpError("RGMP connection exceeds the 64-device definition bound")
            except (OSError, RgmpError, GloveDataError, ValueError) as exc:
                with self._condition:
                    if not self._stop.is_set():
                        self._error = str(exc)
            except Exception as exc:
                self._fatal(f"RGMP reader failed unexpectedly: {exc}")
            finally:
                with self._condition:
                    self._socket = None
                    self._disconnect_locked()
            self._stop.wait(self._reconnect_delay_s)


__all__ = ["LiveTeleopSource", "TeleopFrame"]
