from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .smartglove import HandSide

WRIST = 0
INDEX_MCP = 5
MIDDLE_MCP = 9
PINKY_MCP = 17


class DegeneratePalmFrame(ValueError):
    """Landmarks cannot define a safe palm coordinate frame."""


@dataclass
class PalmFrameNormalizer:
    """Normalize landmarks into a stable wrist-relative palm frame.

    +X points from the pinky MCP toward the index MCP, +Y points from the wrist
    toward the middle MCP, and +Z is ``X cross Y``. The subsequent
    operator-to-MANO transform performs the required side-specific reflection.
    """

    epsilon_m: float = 1e-5
    max_basis_jump_deg: float = 120.0
    _previous: dict[HandSide, np.ndarray] = field(
        default_factory=dict, init=False, repr=False
    )

    def reset(self, side: HandSide | str | None = None) -> None:
        if side is None:
            self._previous.clear()
        else:
            self._previous.pop(HandSide.parse(side), None)

    def basis(self, points: np.ndarray, side: HandSide | str) -> np.ndarray:
        return self._basis(_points(points), HandSide.parse(side))

    def _basis(self, array: np.ndarray, side: HandSide) -> np.ndarray:
        """Compute a basis from landmarks checked by either public entry point."""
        lateral = array[INDEX_MCP] - array[PINKY_MCP]
        forward = array[MIDDLE_MCP] - array[WRIST]
        previous = self._previous.get(side)
        x_axis = _unit(lateral, self.epsilon_m, "index-pinky span")
        forward = forward - x_axis * float(np.dot(forward, x_axis))
        y_axis = _unit(forward, self.epsilon_m, "orthogonal palm-forward vector")
        z_axis = _unit(np.cross(x_axis, y_axis), self.epsilon_m, "palm normal")
        y_axis = _unit(
            np.cross(z_axis, x_axis),
            self.epsilon_m,
            "re-orthogonalized forward",
        )
        rotation = np.column_stack((x_axis, y_axis, z_axis))

        determinant = float(np.linalg.det(rotation))
        if not np.isfinite(determinant) or determinant < 1.0 - 1e-6:
            raise DegeneratePalmFrame(
                f"palm basis is not a proper rotation (det={determinant})"
            )
        if previous is not None:
            relative = previous.T @ rotation
            cosine = np.clip((np.trace(relative) - 1.0) * 0.5, -1.0, 1.0)
            jump_deg = float(np.degrees(np.arccos(cosine)))
            if jump_deg > self.max_basis_jump_deg:
                raise DegeneratePalmFrame(
                    f"palm basis jumped {jump_deg:.1f} degrees "
                    f"(limit {self.max_basis_jump_deg:.1f})"
                )
        self._previous[side] = rotation
        return rotation.copy()

    def normalize(self, points: np.ndarray, side: HandSide | str) -> np.ndarray:
        array = _points(points)
        rotation = self._basis(array, HandSide.parse(side))
        normalized = (array - array[WRIST]) @ rotation
        normalized[WRIST] = 0.0
        return normalized.astype(np.float32)


def _points(points: np.ndarray) -> np.ndarray:
    array = np.asarray(points, dtype=np.float64)
    if array.shape != (21, 3):
        raise ValueError(f"expected 21x3 keypoints, got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError("keypoints contain NaN or infinity")
    return array


def _unit(vector: np.ndarray, epsilon: float, label: str) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm < epsilon:
        raise DegeneratePalmFrame(f"degenerate {label}: norm={norm}")
    return vector / norm
