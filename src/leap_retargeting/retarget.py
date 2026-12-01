from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import yaml

from .contracts import (
    LEAP_V1_URDF_JOINT_NAMES,
    limits_for_side,
    validate_keypoints,
    validate_motor_command,
)
from .ik_solver import IKConfig, IKSolver
from .rokoko.keypoints import PalmFrameNormalizer
from .rokoko.smartglove import HandSide

# Keep palm/operator axes aligned with the pinned LEAP kinematic models.
_OPERATOR_TO_MODEL = {
    HandSide.RIGHT: np.asarray(((0, 0, -1), (-1, 0, 0), (0, 1, 0))),
    HandSide.LEFT: np.asarray(((0, 0, -1), (1, 0, 0), (0, -1, 0))),
}


class RetargetingError(RuntimeError):
    """The input contract, kinematics, or optimizer failed safely."""


@dataclass(frozen=True)
class SolveResult:
    """One retargeting result in physical motor-ID order."""

    positions_rad: np.ndarray
    mean_error_m: float
    iterations: int


def _model_keypoints(points: np.ndarray, side: HandSide) -> np.ndarray:
    """Express palm-relative MediaPipe-21 landmarks in the LEAP model frame."""
    array = np.asarray(points, dtype=np.float64)
    if array.shape != (21, 3) or not np.all(np.isfinite(array)):
        raise ValueError("model transform requires finite 21x3 keypoints")
    centered = array - array[0]
    palm = centered[[0, 5, 9]]
    x_vector = palm[0] - palm[2]
    centered_palm = palm - np.mean(palm, axis=0, keepdims=True)
    _, singular_values, axes = np.linalg.svd(centered_palm)
    if singular_values[0] <= 1.0e-9 or singular_values[1] <= 1.0e-9:
        raise ValueError("model wrist frame is degenerate")
    normal = axes[2]
    x_axis = x_vector - float(np.dot(x_vector, normal)) * normal
    x_norm = float(np.linalg.norm(x_axis))
    if x_norm <= 1.0e-9:
        raise ValueError("model wrist axis is degenerate")
    x_axis /= x_norm
    z_axis = np.cross(x_axis, normal)
    if float(np.dot(z_axis, palm[1] - palm[2])) < 0:
        normal *= -1
        z_axis *= -1
    operator_frame = np.column_stack((x_axis, normal, z_axis))
    transformed = centered @ operator_frame @ _OPERATOR_TO_MODEL[side]
    if not np.all(np.isfinite(transformed)):
        raise ValueError("model transform produced non-finite keypoints")
    transformed[0] = 0.0
    return transformed


class LeapV1Retargeter:
    """Map Rokoko MediaPipe-21 landmarks to bounded LEAP v1 motor positions."""

    def __init__(
        self,
        *,
        side: HandSide | str,
        retarget_config_path: str | Path | None = None,
        low_pass_alpha: float | None = None,
        max_mean_error_m: float = 0.10,
        physical_output: bool = False,
        pose_calibration_path: str | Path | None = None,
    ) -> None:
        self.side = HandSide.parse(side)
        self.pose_calibration = None
        if pose_calibration_path is not None:
            from .calibration import load_profile
            self.pose_calibration = load_profile(pose_calibration_path, self.side)
        settings = {}
        if retarget_config_path is not None:
            payload = yaml.safe_load(Path(retarget_config_path).expanduser().read_text())
            if not isinstance(payload, dict):
                raise ValueError("retargeting config must be a mapping")
            settings = payload.get("retargeting", {})
            if not isinstance(settings, dict) or set(settings) - {"rate_hz"}:
                raise ValueError("retargeting settings support rate_hz")
        self.ik_config = None
        config = (
            IKConfig() if retarget_config_path is None
            else IKConfig.load(retarget_config_path)
        )
        if low_pass_alpha is not None:
            config = replace(config, low_pass_alpha=low_pass_alpha)
        self.ik_config = config
        self.low_pass_alpha = config.low_pass_alpha
        if not np.isfinite(max_mean_error_m) or max_mean_error_m <= 0:
            raise ValueError("max_mean_error_m must be finite and positive")
        self.max_mean_error_m = float(max_mean_error_m)
        self.urdf_path = (
            Path(__file__).resolve().parent / "urdf" / f"leap_v1_{self.side.value}.urdf"
        )
        if not self.urdf_path.is_file():
            raise RetargetingError(
                f"bundled pinned LEAP model does not exist: {self.urdf_path}"
            )
        self.limits_motor = limits_for_side(self.side)
        self.neutral_positions_rad = np.zeros(16, dtype=np.float64)
        self._normalizer = PalmFrameNormalizer()
        self._calibrated = False
        self._last_error_m = float("inf")
        try:
            self._optimizer = IKSolver(
                self.urdf_path, self.side, config=config
            )
        except Exception as exc:
            raise RetargetingError(
                f"cannot build LEAP constrained IK solver: {exc}"
            ) from exc
        joint_names = list(self._optimizer.joint_names)
        try:
            self._motor_to_q = np.asarray(
                [joint_names.index(name) for name in LEAP_V1_URDF_JOINT_NAMES],
                dtype=np.int64,
            )
        except ValueError as exc:
            raise RetargetingError(
                f"LEAP URDF is missing a motor joint: {exc}"
            ) from exc
        if len(set(self._motor_to_q.tolist())) != 16:
            raise RetargetingError("motor joint mapping is not one-to-one")
    @property
    def calibrated(self) -> bool:
        return self._calibrated

    @property
    def calibration_scale(self) -> float | None:
        # Readiness marker, not a fitted global scale; open-hand acceptance is
        # the shared startup gate.
        return 1.0 if self._calibrated else None

    @property
    def last_error_m(self) -> float:
        return self._last_error_m

    @property
    def motor_to_model_q_indices(self) -> tuple[int, ...]:
        return tuple(int(index) for index in self._motor_to_q)

    def reset(self) -> None:
        self._optimizer.reset()
        self._normalizer.reset()
        self._calibrated = False
        self._last_error_m = float("inf")

    def close(self) -> None:
        """Release backend resources after its control thread has stopped."""
        close = getattr(self._optimizer, "close", None)
        if close is not None:
            close()

    def calibrate(self, keypoints_m: np.ndarray) -> float:
        """Initialize from an open pose accepted by the caller."""
        points = validate_keypoints(keypoints_m)
        live_points = points
        if self.pose_calibration is not None:
            # Confirm the glove fit against the saved reference; never silently
            # establish a new thumb origin from this session's spread.
            from .calibration import model_points
            reference = np.asarray(self.pose_calibration["reference_points_m"])
            difference = model_points(points, self.side) - model_points(reference, self.side)
            if np.sqrt(np.mean(np.sum(difference ** 2, axis=1))) > .015:
                raise RetargetingError("Open glove pose differs from the saved calibration by over 15 mm")
            points = reference
        # The saved reference may have a different wrist orientation. Temporal
        # jump detection belongs to today's live input, not the archived wrist.
        if self.pose_calibration is not None:
            self._normalizer.reset()
            self._normalizer.normalize(live_points, self.side)
            normalized = PalmFrameNormalizer().normalize(points, self.side)
        else:
            normalized = self._normalizer.normalize(points, self.side)
        transformed = _model_keypoints(normalized, self.side)
        self._optimizer.reset()
        self._optimizer.calibrate_reference(transformed)
        self._optimizer.pose_calibration = self.pose_calibration
        if self.pose_calibration is not None:
            self._optimizer._open_thumb_tip_y = float(transformed[4, 1])
            self._optimizer._thumb_palm_scale = self.pose_calibration["thumb_lateral_scale"]
        self._calibrated = True
        self._last_error_m = float("inf")
        return 1.0

    def use_saved_reference(self) -> None:
        """Restore hand shape without treating an archived wrist as a live frame."""
        if self.pose_calibration is None:
            raise ValueError("no saved pose calibration was loaded")
        self.calibrate(np.asarray(self.pose_calibration["reference_points_m"]))
        # The first current frame establishes temporal continuity. Archived
        # wrist orientation has no bearing on the user's new session.
        self._normalizer.reset()

    def solve(self, keypoints_m: np.ndarray) -> SolveResult:
        if not self._calibrated:
            raise RetargetingError("retargeter must be calibrated before solve")
        points = validate_keypoints(keypoints_m)
        normalized = self._normalizer.normalize(points, self.side).astype(np.float64)
        transformed = _model_keypoints(normalized, self.side)
        saved_state = self._optimizer.save_state()
        try:
            optimizer_positions = self._optimizer.solve(transformed)
            if optimizer_positions.shape != (16,) or not np.all(
                np.isfinite(optimizer_positions)
            ):
                raise RetargetingError("constrained IK produced an invalid 16-joint result")
            positions = np.clip(
                optimizer_positions[self._motor_to_q],
                self.limits_motor[:, 0],
                self.limits_motor[:, 1],
            )
            positions = validate_motor_command(positions, self.side)
            mean_error = float(self._optimizer.last_mean_error_m)
            if not np.isfinite(mean_error):
                raise RetargetingError("IK solve residual is non-finite")
            if mean_error > self.max_mean_error_m:
                raise RetargetingError(
                    f"mean IK solve residual {mean_error:.4f}m exceeds "
                    f"{self.max_mean_error_m:.4f}m; command rejected"
                )
        except RetargetingError:
            self._optimizer.restore_state(saved_state)
            raise
        except Exception as exc:
            self._optimizer.restore_state(saved_state)
            raise RetargetingError(f"constrained IK failed: {exc}") from exc
        self._last_error_m = mean_error
        return SolveResult(
            positions_rad=positions, mean_error_m=mean_error, iterations=1
        )
