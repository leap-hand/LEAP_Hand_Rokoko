from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

from .contracts import (
    CommandFrame,
    KeypointFrame,
    nonnegative_float,
    positive_float,
    validate_motor_command,
)
from .retarget import LeapV1Retargeter, RetargetingError


class SessionState(str, Enum):
    WAITING_FRAME = "waiting_frame"
    CALIBRATED_WAITING_READY = "calibrated_waiting_ready"
    RAMPING = "ramping"
    TRACKING = "tracking"
    STALE = "stale"
    ERROR = "error"


@dataclass(frozen=True)
class SessionOutput:
    """State snapshot and optional command from one fixed-rate timer tick."""

    state: SessionState
    command: CommandFrame | None
    source_age_s: float | None
    detail: str


class RetargetSession:
    """Overwrite queued glove data and emit at most one command per timer tick."""

    def __init__(
        self,
        retargeter: LeapV1Retargeter,
        *,
        require_ready: bool,
        stale_timeout_s: float = 0.15,
        ramp_duration_s: float = 1.0,
    ) -> None:
        self.stale_timeout_s = positive_float(stale_timeout_s, "stale_timeout_s")
        self.ramp_duration_s = nonnegative_float(ramp_duration_s, "ramp_duration_s")
        self.retargeter = retargeter
        self.side = retargeter.side
        self.require_ready = bool(require_ready)
        self.state = SessionState.WAITING_FRAME
        self.detail = "waiting for a valid 21-point glove frame"
        self._latest: KeypointFrame | None = None
        self._last_solved_sequence: int | None = None
        self._target: CommandFrame | None = None
        self._ramp_start_s: float | None = None
        self._ramp_start_positions = self.retargeter.neutral_positions_rad.copy()
        self._ready_was_satisfied = False

    def submit(self, frame: KeypointFrame) -> None:
        if frame.side is not self.side:
            raise ValueError(
                f"expected {self.side.value} frame, got {frame.side.value}"
            )
        # Latest-only overwrite. Sequence ordering protects against delayed TCP
        # or ROS deliveries replacing a newer command source.
        if self._latest is None or frame.sequence > self._latest.sequence:
            self._latest = frame

    def reset(self) -> None:
        self.retargeter.reset()
        self.state = SessionState.WAITING_FRAME
        self.detail = "waiting for a valid 21-point glove frame"
        self._latest = None
        self._last_solved_sequence = None
        self._target = None
        self._ramp_start_s = None
        self._ramp_start_positions = self.retargeter.neutral_positions_rad.copy()
        self._ready_was_satisfied = False

    def set_ramp_start_positions(self, positions_rad: np.ndarray) -> None:
        """Set the measured model-space pose used at zero-percent ramp.

        Call before satisfying the session's readiness gate. The physical
        LEAP driver handles its own measured-pose ramp independently.
        """
        if self._ready_was_satisfied:
            raise RuntimeError(
                "cannot change ramp start after the ready gate is satisfied"
            )
        self._ramp_start_positions = validate_motor_command(positions_rad, self.side)

    def pause(self, positions_rad: np.ndarray) -> None:
        """Preserve calibration/target and restart the next ramp at measured pose.

        This clears ramp readiness without clearing the latest source frame or
        solver state. The caller must keep ``ready=False`` (with require_ready
        enabled) until explicitly rearmed; pause itself is not a readiness gate.
        Validate before mutation so a bad observation cannot discard an active
        ramp's state. Positions use the same bounded model-space motor order as
        the session's commands.
        """
        measured = validate_motor_command(positions_rad, self.side)
        self._ramp_start_positions = measured
        self._ramp_start_s = None
        self._ready_was_satisfied = False
        self.state = (
            SessionState.CALIBRATED_WAITING_READY
            if self.retargeter.calibrated
            else SessionState.WAITING_FRAME
        )
        self.detail = "paused at measured pose; waiting for the ready gate"

    def tick(self, *, now_s: float, ready: bool) -> SessionOutput:
        now_s = nonnegative_float(now_s, "now_s")
        frame = self._latest
        if frame is None:
            return self._snapshot(None, None)
        age_s = now_s - frame.receipt_time_s
        if age_s < -0.010:
            self.state = SessionState.ERROR
            self.detail = "glove receipt time is in the future"
            return self._snapshot(None, age_s)
        age_s = max(0.0, age_s)
        if age_s > self.stale_timeout_s:
            self.state = SessionState.STALE
            self.detail = (
                f"latest glove frame is {age_s:.3f}s old "
                f"(limit {self.stale_timeout_s:.3f}s); command output stopped"
            )
            self._ramp_start_s = None
            self._ready_was_satisfied = False
            return self._snapshot(None, age_s)

        try:
            if not self.retargeter.calibrated:
                scale = self.retargeter.calibrate(frame.points_m)
                self.detail = (
                    f"calibrated from source sequence {frame.sequence} "
                    f"(scale {scale:.3f})"
                )
            if self._last_solved_sequence != frame.sequence:
                result = self.retargeter.solve(frame.points_m)
                self._target = CommandFrame(
                    side=self.side,
                    source_sequence=frame.sequence,
                    positions_rad=result.positions_rad,
                    mean_error_m=result.mean_error_m,
                )
                self._last_solved_sequence = frame.sequence
        except (ValueError, RetargetingError) as exc:
            self.state = SessionState.ERROR
            self.detail = str(exc)
            return self._snapshot(None, age_s)

        ready_satisfied = bool(ready) or not self.require_ready
        if not ready_satisfied:
            self.state = SessionState.CALIBRATED_WAITING_READY
            self.detail = "calibrated; waiting for the LEAP hardware ready gate"
            self._ramp_start_s = None
            self._ready_was_satisfied = False
            return self._snapshot(None, age_s)

        if not self._ready_was_satisfied:
            self._ready_was_satisfied = True
            self._ramp_start_s = now_s
        target = self._target
        if target is None:
            self.state = SessionState.ERROR
            self.detail = "retargeter produced no target"
            return self._snapshot(None, age_s)

        ramp_start_s = self._ramp_start_s if self._ramp_start_s is not None else now_s
        elapsed_s = max(0.0, now_s - ramp_start_s)
        if self.ramp_duration_s == 0 or elapsed_s + 1e-9 >= self.ramp_duration_s:
            progress = 1.0
        else:
            progress = float(np.clip(elapsed_s / self.ramp_duration_s, 0.0, 1.0))
        if progress < 1.0:
            positions = (
                1.0 - progress
            ) * self._ramp_start_positions + progress * target.positions_rad
            command = CommandFrame(
                side=self.side,
                source_sequence=target.source_sequence,
                positions_rad=positions,
                mean_error_m=target.mean_error_m,
            )
            self.state = SessionState.RAMPING
            self.detail = f"ready gate satisfied; command ramp {100.0 * progress:.0f}%"
        else:
            command = target
            self.state = SessionState.TRACKING
            self.detail = f"tracking source sequence {target.source_sequence}"
        return self._snapshot(command, age_s)

    def _snapshot(
        self,
        command: CommandFrame | None,
        source_age_s: float | None,
    ) -> SessionOutput:
        return SessionOutput(
            state=self.state,
            command=command,
            source_age_s=source_age_s,
            detail=self.detail,
        )
