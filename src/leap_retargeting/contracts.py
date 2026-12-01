from __future__ import annotations

import math
from dataclasses import dataclass
from typing import SupportsFloat

import numpy as np

from .rokoko.keypoints import PalmFrameNormalizer
from .rokoko.smartglove import HandSide

LEAP_V1_MOTOR_IDS: tuple[int, ...] = tuple(range(16))
LEAP_V1_URDF_JOINT_NAMES: tuple[str, ...] = tuple(
    str(index) for index in LEAP_V1_MOTOR_IDS
)
LEAP_V1_ROS_JOINT_NAMES: tuple[str, ...] = tuple(
    f"finger_joint_{index}" for index in LEAP_V1_MOTOR_IDS
)

# Model-space radians, in physical motor-ID order 0..15. Hardware-space
# Dynamixel positions are a driver concern and are intentionally not produced
# here. The official v1 driver convention is model + pi.
RIGHT_MODEL_LIMITS_RAD = np.asarray(
    [
        [-1.047, 1.047],
        [-0.314, 2.230],
        [-0.506, 1.885],
        [-0.366, 2.042],
        [-1.047, 1.047],
        [-0.314, 2.230],
        [-0.506, 1.885],
        [-0.366, 2.042],
        [-1.047, 1.047],
        [-0.314, 2.230],
        [-0.506, 1.885],
        [-0.366, 2.042],
        [-0.349, 2.094],
        [-0.470, 2.443],
        [-1.200, 1.900],
        [-1.340, 1.880],
    ],
    dtype=np.float64,
)
LEFT_MODEL_LIMITS_RAD = RIGHT_MODEL_LIMITS_RAD.copy()
LEFT_MODEL_LIMITS_RAD[12] = (-2.094, 0.349)
LEFT_MODEL_LIMITS_RAD[13] = (-2.443, 0.470)


class RetargetingContractError(ValueError):
    """A frame violates the finite, shape, side, or time contract."""


def finite_float(value: SupportsFloat | str, name: str) -> float:
    """Convert a numeric option and reject non-finite values with its field name."""
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


def positive_float(value: SupportsFloat | str, name: str) -> float:
    """Return a finite float strictly greater than zero."""
    result = finite_float(value, name)
    if result <= 0:
        raise ValueError(f"{name} must be positive")
    return result


def nonnegative_float(value: SupportsFloat | str, name: str) -> float:
    """Return a finite float greater than or equal to zero."""
    result = finite_float(value, name)
    if result < 0:
        raise ValueError(f"{name} must be non-negative")
    return result


def limits_for_side(side: HandSide | str) -> np.ndarray:
    """Return a defensive copy of the side-specific model-space limits."""
    parsed = HandSide.parse(side)
    limits = (
        LEFT_MODEL_LIMITS_RAD if parsed is HandSide.LEFT else RIGHT_MODEL_LIMITS_RAD
    )
    return limits.copy()


def validate_keypoints(
    points: np.ndarray,
    *,
    max_abs_m: float = 10.0,
) -> np.ndarray:
    """Return a copied 21x3 finite meter array in MediaPipe order."""
    array = np.asarray(points, dtype=np.float64)
    if array.shape != (21, 3):
        raise RetargetingContractError(f"expected 21x3 keypoints, got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise RetargetingContractError("keypoints contain NaN or infinity")
    if not np.isfinite(max_abs_m) or max_abs_m <= 0:
        raise ValueError("max_abs_m must be finite and positive")
    maximum = float(np.max(np.abs(array)))
    if maximum > max_abs_m:
        raise RetargetingContractError(
            f"keypoints exceed the {max_abs_m:g} m coordinate bound ({maximum:g} m)"
        )
    return array.copy()


def validate_open_hand_calibration(
    points_m: np.ndarray,
    *,
    min_extension_ratio: float = 0.78,
    min_thumb_extension_ratio: float = 0.90,
    min_palm_span_m: float = 0.02,
    max_palm_span_m: float = 0.20,
    min_segment_m: float = 0.004,
    min_thumb_spread_deg: float = 10.0,
    min_thumb_tip_gap_m: float = 0.05,
) -> dict[str, float]:
    """Accept extended fingers with the thumb spread away from the palm."""
    points = validate_keypoints(points_m)
    if not 0.5 <= min_extension_ratio <= 0.99:
        raise ValueError("min_extension_ratio must be in [0.5, 0.99]")
    if not 0.5 <= min_thumb_extension_ratio <= 0.99:
        raise ValueError("min_thumb_extension_ratio must be in [0.5, 0.99]")
    if not np.isfinite(min_thumb_spread_deg) or not 0 < min_thumb_spread_deg < 90:
        raise ValueError("min_thumb_spread_deg must be finite and in (0, 90)")
    if not np.isfinite(min_thumb_tip_gap_m) or min_thumb_tip_gap_m <= 0:
        raise ValueError("min_thumb_tip_gap_m must be finite and positive")
    palm_span = float(np.linalg.norm(points[5] - points[17]))
    palm_forward = float(np.linalg.norm(points[9] - points[0]))
    if not min_palm_span_m <= palm_span <= max_palm_span_m:
        raise RetargetingContractError(
            f"open-hand palm span {palm_span:.4f}m is outside "
            f"[{min_palm_span_m:.4f}, {max_palm_span_m:.4f}]m"
        )
    if not min_palm_span_m * 0.75 <= palm_forward <= max_palm_span_m:
        raise RetargetingContractError(
            f"open-hand wrist-to-middle-MCP length {palm_forward:.4f}m is implausible"
        )

    ratios: dict[str, float] = {}
    for name, indices, threshold in (
        ("thumb", (1, 2, 3, 4), min_thumb_extension_ratio),
        ("index", (5, 6, 7, 8), min_extension_ratio),
        ("middle", (9, 10, 11, 12), min_extension_ratio),
        ("ring", (13, 14, 15, 16), min_extension_ratio),
        ("little", (17, 18, 19, 20), min_extension_ratio),
    ):
        chain = points[np.asarray(indices)]
        segments = np.linalg.norm(np.diff(chain, axis=0), axis=1)
        if np.any(segments < min_segment_m):
            raise RetargetingContractError(
                f"open-hand {name} chain contains a collapsed segment"
            )
        ratio = float(np.linalg.norm(chain[-1] - chain[0]) / np.sum(segments))
        ratios[name] = ratio
        if ratio < threshold:
            raise RetargetingContractError(
                f"open-hand {name} extension ratio {ratio:.3f} is below {threshold:.3f}"
            )

    # Straightness alone also accepts a straight thumb swept across the palm,
    # or a pinch with an only slightly bent index finger. Capturing either as
    # the zero-sweep reference changes every subsequent thumb target. Use the
    # same anatomical palm frame on both sides, independent of wrist attitude.
    tip_gaps = np.linalg.norm(points[[8, 12, 16, 20]] - points[4], axis=1)
    closest = int(np.argmin(tip_gaps))
    if tip_gaps[closest] < min_thumb_tip_gap_m:
        finger = ("index", "middle", "ring", "little")[closest]
        raise RetargetingContractError(
            f"open-hand thumb-to-{finger} gap {tip_gaps[closest]:.3f}m is below "
            f"{min_thumb_tip_gap_m:.3f}m; open the fingers and spread the thumb"
        )
    lateral = (points[5] - points[17]) / palm_span
    forward = points[9] - points[0]
    forward -= lateral * float(np.dot(forward, lateral))
    forward_length = float(np.linalg.norm(forward))
    if forward_length < min_segment_m:
        raise RetargetingContractError("open-hand palm-forward frame is degenerate")
    forward /= forward_length
    metacarpal = points[2] - points[1]
    thumb_spread_deg = float(np.degrees(np.arctan2(
        np.dot(metacarpal, lateral), np.dot(metacarpal, forward)
    )))
    if thumb_spread_deg < min_thumb_spread_deg:
        raise RetargetingContractError(
            f"open-hand thumb spread {thumb_spread_deg:.1f} deg is below "
            f"{min_thumb_spread_deg:.1f} deg; move the thumb outward, away from the palm"
        )
    return {
        "palm_span_m": palm_span,
        "palm_forward_m": palm_forward,
        "thumb_spread_deg": thumb_spread_deg,
        "min_thumb_tip_gap_m": float(tip_gaps[closest]),
        **{f"{name}_extension_ratio": ratio for name, ratio in ratios.items()},
    }


def validate_motor_command(
    positions_rad: np.ndarray,
    side: HandSide | str,
    *,
    tolerance_rad: float = 1e-9,
) -> np.ndarray:
    """Validate a finite 16-vector against the v1 model-space limits."""
    array = np.asarray(positions_rad, dtype=np.float64)
    if array.shape != (16,):
        raise RetargetingContractError(
            f"expected 16 motor positions, got {array.shape}"
        )
    if not np.all(np.isfinite(array)):
        raise RetargetingContractError("motor command contains NaN or infinity")
    limits = limits_for_side(side)
    if np.any(array < limits[:, 0] - tolerance_rad) or np.any(
        array > limits[:, 1] + tolerance_rad
    ):
        raise RetargetingContractError(
            "motor command exceeds side-specific model limits"
        )
    return array.copy()


@dataclass(frozen=True)
class KeypointFrame:
    """One latest-only glove frame using a monotonic host receipt time."""

    side: HandSide
    receipt_time_s: float
    sequence: int
    points_m: np.ndarray
    device_id: int | None = None
    wrist_orientation_xyzw: np.ndarray | None = None

    def __post_init__(self) -> None:
        side = HandSide.parse(self.side)
        receipt_time_s = float(self.receipt_time_s)
        if not np.isfinite(receipt_time_s) or receipt_time_s < 0:
            raise RetargetingContractError(
                "receipt_time_s must be finite and non-negative"
            )
        if isinstance(self.sequence, bool) or not isinstance(self.sequence, int):
            raise RetargetingContractError("sequence must be an integer")
        if self.sequence < 0:
            raise RetargetingContractError("sequence must be non-negative")
        device_id = self.device_id
        if device_id is not None:
            if isinstance(device_id, bool) or not isinstance(device_id, int):
                raise RetargetingContractError("device_id must be an integer or None")
            if not 0 <= device_id <= 0xFFFFFFFF:
                raise RetargetingContractError("device_id must be in [0, 4294967295]")
        points = validate_keypoints(self.points_m)
        points.setflags(write=False)
        wrist_orientation = self.wrist_orientation_xyzw
        if wrist_orientation is not None:
            wrist_orientation = np.asarray(wrist_orientation, dtype=np.float64)
            if wrist_orientation.shape != (4,) or not np.all(
                np.isfinite(wrist_orientation)
            ):
                raise RetargetingContractError(
                    "wrist_orientation_xyzw must contain four finite values"
                )
            norm = float(np.linalg.norm(wrist_orientation))
            if norm < 1.0e-9:
                raise RetargetingContractError("wrist_orientation_xyzw has zero norm")
            wrist_orientation = wrist_orientation / norm
            wrist_orientation.setflags(write=False)
        object.__setattr__(self, "side", side)
        object.__setattr__(self, "receipt_time_s", receipt_time_s)
        object.__setattr__(self, "points_m", points)
        object.__setattr__(self, "device_id", device_id)
        object.__setattr__(self, "wrist_orientation_xyzw", wrist_orientation)


class OpenReferenceWindow:
    """Acquire 0.4 s of fresh open poses within 3 mm pairwise landmark RMS."""

    def __init__(self, stale_timeout_s: float = 0.15) -> None:
        self.stale_timeout_s = stale_timeout_s
        self.reset()

    def reset(self) -> None:
        self._samples: list[tuple[KeypointFrame, np.ndarray]] = []
        self._last_poll_s: float | None = None
        self._ready: tuple[KeypointFrame, dict[str, float]] | None = None

    def update(
        self, frame: KeypointFrame, *, now_s: float,
    ) -> tuple[KeypointFrame, dict[str, float]] | None:
        try:
            if not 0 <= now_s - frame.receipt_time_s <= self.stale_timeout_s:
                raise ValueError("Open-reference input is stale; hold your hand open and still")
            metrics = validate_open_hand_calibration(frame.points_m)
            # A new basis per sample ignores rigid wrist motion, including large
            # rotations; only the palm-relative landmark shape must stay still.
            shape = PalmFrameNormalizer().normalize(frame.points_m, frame.side)
        except ValueError:
            self.reset()
            raise
        if self._samples:
            previous = self._samples[-1][0]
            if (
                (frame.side, frame.device_id) != (previous.side, previous.device_id)
                or frame.sequence < previous.sequence
                or now_s - self._last_poll_s > self.stale_timeout_s
            ):
                self.reset()
            elif frame.sequence == previous.sequence:
                self._last_poll_s = now_s
                return self._ready
            elif not 0 < frame.receipt_time_s - previous.receipt_time_s <= self.stale_timeout_s:
                self.reset()
        self._last_poll_s = now_s
        # Retain one sample at/before the start of the rolling 0.4 s window.
        while (len(self._samples) > 1
               and self._samples[1][0].receipt_time_s <= frame.receipt_time_s - 0.4):
            self._samples.pop(0)
        if self._samples:
            differences = np.asarray([s for _, s in self._samples]) - shape
            rms = np.sqrt(np.mean(np.sum(differences * differences, axis=2), axis=1))
            if np.max(rms) > 0.003:
                self._samples.clear()
                self._ready = None
        self._samples.append((frame, shape))
        if frame.receipt_time_s - self._samples[0][0].receipt_time_s >= 0.4:
            # Preserve an actual source frame and its identity, never a world-
            # coordinate average of poses acquired while the wrist moves.
            self._ready = (frame, metrics)
        return self._ready


@dataclass(frozen=True)
class CommandFrame:
    """One LEAP v1 command in physical motor-ID order and model radians."""

    side: HandSide
    source_sequence: int
    positions_rad: np.ndarray
    mean_error_m: float

    def __post_init__(self) -> None:
        side = HandSide.parse(self.side)
        if isinstance(self.source_sequence, bool) or not isinstance(
            self.source_sequence, int
        ):
            raise RetargetingContractError("source_sequence must be an integer")
        if self.source_sequence < 0:
            raise RetargetingContractError("source_sequence must be non-negative")
        positions = validate_motor_command(self.positions_rad, side)
        mean_error_m = float(self.mean_error_m)
        if not np.isfinite(mean_error_m) or mean_error_m < 0:
            raise RetargetingContractError(
                "mean_error_m must be finite and non-negative"
            )
        positions.setflags(write=False)
        object.__setattr__(self, "side", side)
        object.__setattr__(self, "positions_rad", positions)
        object.__setattr__(self, "mean_error_m", mean_error_m)


