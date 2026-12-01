from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, fields
from pathlib import Path
import time

import numpy as np
import pinocchio as pin
import yaml

from .contracts import limits_for_side, validate_motor_command
from .rokoko.smartglove import HandSide

# Explicit anatomical joint centers. In the LEAP URDF, the link named `dip`
# begins at the PIP joint, while `fingertip` begins at the DIP joint.
_CHAINS = (
    ("thumb_pip", "thumb_dip", "thumb_fingertip", "thumb_tip_head"),
    ("mcp_joint", "dip", "fingertip", "index_tip_head"),
    ("mcp_joint_2", "dip_2", "fingertip_2", "middle_tip_head"),
    ("mcp_joint_3", "dip_3", "fingertip_3", "ring_tip_head"),
)
_SOURCE_CHAINS = np.asarray(
    ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16))
)


@dataclass(frozen=True)
class IKConfig:
    """Dimensionless weights; position errors are normalized by tolerances."""

    low_pass_alpha: float = 0.35
    max_iterations: int = 12
    max_solve_time_ms: float = 12.0
    max_step_rad: float = 0.4
    position_weight: float = 1.0
    direction_weight: float = 4.0
    proximal_direction_weight: float = 20.0
    middle_direction_weight: float = 4.0
    thumb_direction_weight: float = 0.2
    thumb_free_direction_scale: float = 1.0
    thumb_sweep_gain: float = 1.5
    thumb_sweep_lift_rad: float = 0.0
    thumb_palm_width_blend: float = 0.0
    thumb_reference_x_sign: float = 0.0  # 0 infers the model's palm handedness
    finger_curl_gain: float = 1.0
    pinch_weight: float = 5.0
    ring_pinch_multiplier: float = 1.0
    pad_opposition_weight: float = 5.0
    temporal_weight: float = 0.02
    posture_weight: float = 0.002
    collision_weight: float = 20.0
    position_tolerance_m: float = 0.025
    pinch_tolerance_m: float = 0.01
    collision_tolerance_m: float = 0.002
    collision_margin_m: float = 0.0003
    palm_clearance_m: float = 0.001
    pinch_close_m: float = 0.02
    pinch_far_m: float = 0.05

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if field.name == "thumb_reference_x_sign":
                if isinstance(value, bool) or value not in (-1.0, 0.0, 1.0):
                    raise ValueError("IK thumb_reference_x_sign must be -1, 0 or 1")
                continue
            if isinstance(value, bool) or not np.isfinite(value) or value < 0:
                raise ValueError(f"IK {field.name} must be finite and nonnegative")
        if not 0 < self.low_pass_alpha <= 1:
            raise ValueError("IK low_pass_alpha must be in (0, 1]")
        if not 0 < self.finger_curl_gain <= 2:
            raise ValueError("IK finger_curl_gain must be in (0, 2]")
        if self.thumb_sweep_lift_rad > np.pi / 4:
            raise ValueError("IK thumb_sweep_lift_rad must be in [0, pi/4]")
        if self.thumb_palm_width_blend > 1:
            raise ValueError("IK thumb_palm_width_blend must be in [0, 1]")
        if self.thumb_free_direction_scale > 1:
            raise ValueError("IK thumb_free_direction_scale must be in [0, 1]")
        if int(self.max_iterations) != self.max_iterations or self.max_iterations < 1:
            raise ValueError("IK max_iterations must be a positive integer")
        if self.max_solve_time_ms <= 0 or self.max_step_rad <= 0:
            raise ValueError("IK solve time and step limits must be positive")
        if (
            min(
                self.position_tolerance_m,
                self.pinch_tolerance_m,
                self.collision_tolerance_m,
            )
            <= 0
        ):
            raise ValueError("IK residual tolerances must be positive")
        if self.pinch_far_m <= self.pinch_close_m:
            raise ValueError("IK pinch_far_m must exceed pinch_close_m")
        if (
            self.position_weight
            + self.direction_weight
            + self.proximal_direction_weight
            + self.middle_direction_weight
            <= 0
        ):
            raise ValueError("IK requires a positive hand-shape objective")

    @classmethod
    def load(cls, path: str | Path) -> IKConfig:
        payload = yaml.safe_load(Path(path).expanduser().read_text())
        if not isinstance(payload, dict):
            raise ValueError("IK config must contain one mapping")
        payload = payload.get("ik", payload)
        if not isinstance(payload, dict):
            raise ValueError("IK section must contain one mapping")
        unknown = set(payload) - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"unknown IK parameters: {sorted(unknown)}")
        return cls(**payload)


class _MeshGeometry:
    """Actual preview-mesh distances and derivatives in optimizer joint order."""

    def __init__(self, side: HandSide, joint_names: tuple[str, ...]) -> None:
        import mujoco

        from .mujoco_runtime import (
            _MJCF_JOINT_BY_MOTOR,
            _MJCF_POSITION_SIGN,
            BimanualMujocoRuntime,
        )

        self.mj = mujoco
        self.runtime = BimanualMujocoRuntime()
        self.model, self.data = self.runtime.model, self.runtime.data
        self.side = side
        self.motor_order = np.asarray([joint_names.index(str(i)) for i in range(16)])
        names = _MJCF_JOINT_BY_MOTOR[side]
        self.dofs = np.asarray(
            [self.model.joint(f"{side.value}_{name}").dofadr[0] for name in names]
        )
        self._qpos_addresses = np.asarray(
            [self.model.joint(f"{side.value}_{name}").qposadr[0] for name in names]
        )
        self.signs = _MJCF_POSITION_SIGN[side]
        self.geometry = {}
        for finger in ("th", "if", "mf", "rf"):
            self.geometry[finger] = [
                self.model.geom(f"{side.value}_{finger}_{part}").id
                for part in ("tip", "ds_visual", "px_visual")
            ]
        self.pinch_pairs = [
            (self.geometry["th"][0], self.geometry[p][0]) for p in ("if", "mf", "rf")
        ]
        groups = list(self.geometry.values())
        self.clearance_pairs = [
            (a, b)
            for i, g in enumerate(groups)
            for h in groups[i + 1 :]
            for a in g
            for b in h
        ]
        # The thumb must pass in front of the palm, not through it. Only its
        # tip and distal shell are checked: the mounted proximal mesh overlaps
        # the palm's convex hull even at the model's valid zero pose.
        palm = self.model.geom(f"{side.value}_palm_visual").id
        self.palm_pairs = {(a, palm) for a in self.geometry["th"][:2]}
        self.clearance_pairs.extend(sorted(self.palm_pairs))
        self._bound_ids = np.asarray([i for group in groups for i in group] + [palm])
        self._bound_index = {int(i): k for k, i in enumerate(self._bound_ids)}
        self._clearance_indices = np.asarray(
            [
                (self._bound_index[a], self._bound_index[b])
                for a, b in self.clearance_pairs
            ]
        ).T
        self._local_bounds = self.model.geom_aabb[self._bound_ids].copy()
        self._distance_bounds = None
        self._last_q: np.ndarray | None = None
        self._distance_cache: dict[
            tuple[int, int], tuple[float, float, np.ndarray, np.ndarray | None]
        ] = {}
        self._jac = np.zeros((3, self.model.nv))
        self._pad_bodies = {
            finger: self.model.body(f"{side.value}_{finger}_ds").id
            for finger in self.geometry
        }

    def pad_normal(self, finger: str, gradient: bool) -> tuple[np.ndarray, np.ndarray]:
        """Normal of the opposing flat patch on the pinned fingertip OBJ.

        The assets use +X for the thumb patch and -X for finger patches;
        their vertices are expressed directly in the distal body frame.
        """
        body = self._pad_bodies[finger]
        normal = self.data.xmat[body].reshape(3, 3)[:, 0] * (
            1.0 if finger == "th" else -1.0
        )
        derivative = np.zeros((3, 16))
        if gradient:
            self.mj.mj_jacBody(self.model, self.data, None, self._jac, body)
            angular = self._jac[:, self.dofs] * self.signs
            derivative[:, self.motor_order] = np.cross(angular.T, normal).T
        return normal, derivative

    def update(self, q: np.ndarray) -> None:
        # Reuse geometry only for bit-identical joint vectors, never nearby poses.
        if self._last_q is not None and np.array_equal(q, self._last_q):
            return
        positions = validate_motor_command(q[self.motor_order], self.side)
        self.data.qpos[self._qpos_addresses] = positions * self.signs
        self.data.qvel[:] = 0.0
        # Distances need body/geom transforms; mj_jac also needs cdof and
        # subtree_com from mj_comPos. Full forward dynamics is unnecessary in
        # this private geometry model. The simulation runtime remains unchanged.
        self.mj.mj_kinematics(self.model, self.data)
        self.mj.mj_comPos(self.model, self.data)
        # A box enclosing each mesh gives a conservative distance lower bound.
        # Distant pairs cannot contribute to the collision objective; retain
        # exact mesh distances and Jacobians for every potentially active pair.
        rotations = self.data.geom_xmat[self._bound_ids].reshape(-1, 3, 3)
        centers = self.data.geom_xpos[self._bound_ids] + np.einsum(
            "gij,gj->gi", rotations, self._local_bounds[:, :3]
        )
        extents = np.einsum(
            "gij,gj->gi", np.abs(rotations), self._local_bounds[:, 3:]
        )
        gaps = np.maximum(
            np.abs(centers[:, None] - centers[None, :])
            - extents[:, None]
            - extents[None, :],
            0.0,
        )
        self._distance_bounds = np.linalg.norm(gaps, axis=2)
        self._distance_cache.clear()
        self._last_q = q.copy()

    def nearby_clearance_pairs(self, cutoff: float) -> Iterable[tuple[int, int]]:
        """Conservatively retain all pairs that can have an active penalty."""
        if self._distance_bounds is None:
            return self.clearance_pairs
        active = np.flatnonzero(
            self._distance_bounds[tuple(self._clearance_indices)] <= cutoff + 1e-9
        )
        return (self.clearance_pairs[i] for i in active)

    def distance(
        self,
        a: int,
        b: int,
        cutoff: float,
        gradient: bool,
        *,
        gradient_cutoff: float | None = None,
    ) -> tuple[float, np.ndarray]:
        if (
            self._distance_bounds is not None
            and self._distance_bounds[self._bound_index[a], self._bound_index[b]]
            > cutoff + 1e-9
        ):
            return cutoff, np.zeros(16)
        key = (a, b)
        cached = self._distance_cache.get(key)
        if cached is not None and cached[0] >= cutoff:
            query_cutoff, raw_distance, closest, derivative = cached
            distance = min(raw_distance, cutoff)
        else:
            query_cutoff = cutoff
            closest = np.zeros(6)
            raw_distance = distance = float(
                self.mj.mj_geomDistance(self.model, self.data, a, b, cutoff, closest)
            )
            derivative = None
            self._distance_cache[key] = (cutoff, distance, closest, None)
        if not gradient or distance >= (
            cutoff if gradient_cutoff is None else min(cutoff, gradient_cutoff)
        ):
            return distance, np.zeros(16)
        if derivative is not None:
            return distance, derivative.copy()
        derivative = np.zeros(16)
        delta = closest[3:] - closest[:3]
        length = np.linalg.norm(delta)
        if length < 1e-10:
            # Avoid a fabricated gradient at an undefined contact normal.
            return distance, derivative
        normal = delta / length * (1 if distance >= 0 else -1)
        self.mj.mj_jac(
            self.model,
            self.data,
            self._jac,
            None,
            closest[:3],
            int(self.model.geom_bodyid[a]),
        )
        ja = self._jac[:, self.dofs].copy() * self.signs
        self.mj.mj_jac(
            self.model,
            self.data,
            self._jac,
            None,
            closest[3:],
            int(self.model.geom_bodyid[b]),
        )
        jb = self._jac[:, self.dofs] * self.signs
        derivative[self.motor_order] = normal @ (jb - ja)
        self._distance_cache[key] = (
            query_cutoff, raw_distance, closest, derivative.copy()
        )
        return distance, derivative


@dataclass(frozen=True)
class IKState:
    qpos: np.ndarray
    filtered: np.ndarray | None
    last_cost: float
    last_mean_error_m: float


def _bounded_quadratic_step(
    hessian: np.ndarray, gradient: np.ndarray,
    lower: np.ndarray, upper: np.ndarray,
) -> np.ndarray:
    """Active-set solution of a positive-definite box-constrained local model.

    Zero is feasible because these bounds describe an increment from the
    current bounded pose. Re-solve free joints when another joint hits a limit;
    clipping an unconstrained step loses this coupling and can stall a sweep.
    """
    step = np.zeros_like(gradient)
    active = np.where(
        (lower >= -1e-10) & (gradient > 0), -1,
        np.where((upper <= 1e-10) & (gradient < 0), 1, 0),
    )
    for _ in range(3 * gradient.size):
        free, fixed = active == 0, active != 0
        proposal = step.copy()
        if np.any(free):
            proposal[free] = np.linalg.solve(
                hessian[np.ix_(free, free)],
                -gradient[free] - hessian[np.ix_(free, fixed)] @ step[fixed],
            )
        direction = proposal - step
        alpha, hit, hit_sign = 1.0, -1, 0
        for i in np.flatnonzero(free):
            if direction[i] > 1e-12 and proposal[i] > upper[i]:
                fraction = (upper[i] - step[i]) / direction[i]
                if fraction < alpha:
                    alpha, hit, hit_sign = fraction, i, 1
            elif direction[i] < -1e-12 and proposal[i] < lower[i]:
                fraction = (lower[i] - step[i]) / direction[i]
                if fraction < alpha:
                    alpha, hit, hit_sign = fraction, i, -1
        step = np.clip(step + alpha * direction, lower, upper)
        if hit >= 0:
            active[hit] = hit_sign
            continue
        derivative = hessian @ step + gradient
        violation = np.where(
            active == -1, -derivative, np.where(active == 1, derivative, 0.0)
        )
        if np.max(violation) <= 1e-8:
            break
        active[int(np.argmax(violation))] = 0
    return step


class IKSolver:
    """Continuous hand-shape and surface-pinch objective with analytic gradients."""

    def __init__(
        self,
        urdf_path: str | Path,
        side: HandSide | str,
        *,
        config: IKConfig | None = None,
    ) -> None:
        self.side = HandSide.parse(side)
        self.config = config or IKConfig()
        self.model = pin.buildModelFromUrdf(str(Path(urdf_path).resolve()))
        self.data = self.model.createData()
        # Keep Pinocchio's movable-joint order, which is also its qpos order.
        self.joint_names = tuple(
            name for name, nq in zip(self.model.names, self.model.nqs) if nq > 0
        )
        if (
            set(self.joint_names) != {str(i) for i in range(16)}
            or self.model.nq != 16
            or self.model.nv != 16
        ):
            raise ValueError("IK requires the fixed-base 16-joint LEAP model")
        self._ids = np.asarray(
            [[self._link_index(n) for n in chain] for chain in _CHAINS]
        )
        self._motor_indices = np.asarray([int(n) for n in self.joint_names])
        limits = limits_for_side(self.side)[self._motor_indices]
        self._lower = np.maximum(limits[:, 0], self.model.lowerPositionLimit)
        self._upper = np.minimum(limits[:, 1], self.model.upperPositionLimit)
        self._geometry = _MeshGeometry(self.side, self.joint_names)
        self._identity = np.eye(16)
        self._rest, _ = self._kinematics(np.zeros(16), False)
        self._lengths = np.linalg.norm(np.diff(self._rest, axis=1), axis=2)
        self._target_rest = self._rest.copy()
        # Model-specific housing offsets are configuration, not a different
        # algorithm for each hand. Native FK, limits and motor signs stay intact.
        origin_x = self._rest[0, 0, 0]
        reference_sign = self.config.thumb_reference_x_sign or float(
            np.sign(self._rest[1, 0, 1] - self._rest[3, 0, 1])
        )
        self._target_rest[0, :, 0] = origin_x + reference_sign * (
            self._rest[0, :, 0] - origin_x
        )
        self._thumb_target_offset = self._rest[0, 3] - self._target_rest[0, 3]
        direction_links = (
            ("thumb_pip", "thumb_dip", "thumb_fingertip"),
            ("pip", "dip", "fingertip"),
            ("pip_2", "dip_2", "fingertip_2"),
            ("pip_3", "dip_3", "fingertip_3"),
        )
        self._direction_ids = np.asarray(
            [[self._link_index(n) for n in chain] for chain in direction_links]
        )
        self._rest_directions = np.diff(self._target_rest, axis=1) / self._lengths[:, :, None]
        # For the fingers, directions follow the three phalanges, not secants
        # across the offset motor housings or the lateral fingertip-site offset.
        self._rest_directions[1:] = np.asarray([0.0, 0.0, 1.0])
        self._local_directions = np.asarray(
            [
                [
                    self.data.oMf[int(fid)].rotation.T @ self._rest_directions[f, s]
                    for s, fid in enumerate(row)
                ]
                for f, row in enumerate(self._direction_ids)
            ]
        )
        self._direction_weights = np.broadcast_to(
            np.asarray(
                [
                    self.config.proximal_direction_weight,
                    self.config.middle_direction_weight,
                    self.config.direction_weight,
                ]
            ) / 4,
            (4, 3),
        ).copy()
        self._direction_weights[0] *= self.config.thumb_direction_weight
        self.pose_calibration = None
        self.reset()

    def _link_index(self, name: str) -> int:
        index = self.model.getFrameId(name, pin.BODY)
        if index >= self.model.nframes:
            raise ValueError(f"IK model is missing body link {name!r}")
        return index

    def reset(self) -> None:
        self._q = np.clip(np.zeros(16), self._lower, self._upper)
        self._filtered = None
        self.last_cost = float("inf")
        self.last_mean_error_m = float("inf")
        self._reference_rotations = np.broadcast_to(np.eye(3), (4, 3, 3, 3)).copy()
        self._direction_rotations = self._reference_rotations.copy()
        self._open_thumb_heading: float | None = None
        self._open_thumb_tip_y: float | None = None
        self._thumb_palm_scale: float | None = None

    def calibrate_reference(self, keypoints: np.ndarray) -> None:
        """Align the accepted open pose with the robot's straight reference.

        Stores bone rotations and the source thumb's palm-plane heading.
        Subsequent bending/spreading remains continuous input to the optimizer;
        no joint pose is substituted.
        """
        source = np.diff(np.asarray(keypoints)[_SOURCE_CHAINS], axis=1)
        target = np.diff(self._target_rest, axis=1)
        for f in range(4):
            for s in range(3):
                for destination, b in (
                    (self._reference_rotations, target[f, s]),
                    (self._direction_rotations, self._rest_directions[f, s]),
                ):
                    a = source[f, s]
                    if min(np.linalg.norm(a), np.linalg.norm(b)) < 1e-5:
                        raise ValueError("cannot calibrate a collapsed IK bone")
                    a = a / np.linalg.norm(a)
                    b = b / np.linalg.norm(b)
                    cross = np.cross(a, b)
                    cosine = float(np.clip(a @ b, -1, 1))
                    if cosine < -0.999999:
                        raise ValueError(
                            "open reference bone opposes robot frame; check handedness"
                        )
                    skew = np.asarray(
                        [
                            [0, -cross[2], cross[1]],
                            [cross[2], 0, -cross[0]],
                            [-cross[1], cross[0], 0],
                        ]
                    )
                    destination[f, s] = np.eye(3) + skew + skew @ skew / (1 + cosine)
        # Sweep belongs to the metacarpal (CMC -> MCP), not the tip chord.
        # Curling MCP/IP can reverse the tip chord's palm-plane projection
        # even when the metacarpal has not moved.
        self._open_thumb_heading = self._palm_heading(keypoints[2] - keypoints[1])
        if self.config.thumb_palm_width_blend > 0:
            source_width = float(keypoints[13, 1] - keypoints[5, 1])
            robot_width = float(self._rest[3, 0, 1] - self._rest[1, 0, 1])
            if abs(source_width) < 1e-5 or robot_width / source_width <= 0:
                raise ValueError("thumb sweep requires a valid handed palm span")
            self._open_thumb_tip_y = float(keypoints[4, 1])
            self._thumb_palm_scale = robot_width / source_width

    @staticmethod
    def _palm_heading(vector: np.ndarray) -> float:
        # The operator-to-MANO adapter expresses both hands in a frame with
        # palm normal X and palm plane YZ. Measure sweep from forward (+Z)
        # toward lateral (+Y); handedness is already represented in the input.
        if np.linalg.norm(vector[1:]) < 1e-5:
            raise ValueError("thumb palm-plane heading is undefined")
        return float(np.arctan2(vector[1], vector[2]))

    def _align_thumb_sweep(
        self, points: np.ndarray, tips: np.ndarray, directions: np.ndarray
    ) -> None:
        if self._open_thumb_heading is None:
            raise RuntimeError("IK requires an open reference before retargeting")
        metacarpal = points[2] - points[1]
        delta = self._palm_heading(metacarpal) - self._open_thumb_heading
        delta = float(np.arctan2(np.sin(delta), np.cos(delta)))
        origin = self._rest[0, 0]
        rest_heading = self._palm_heading(self._target_rest[0, 1] - origin)
        gain = (self.config.thumb_sweep_gain if self.pose_calibration is None
                else self.pose_calibration["thumb_sweep_gain"])
        target_heading = rest_heading + gain * delta
        vector = tips[0] - origin
        # Compute the shared rotation from the base segment only. Using the
        # reconstructed tip here couples distal curl back into base sweep and
        # rotates even the fixed proximal direction when the tip folds inward.
        mapped_metacarpal = self._reference_rotations[0, 0] @ metacarpal
        angle = self._palm_heading(mapped_metacarpal) - target_heading
        cosine, sine = np.cos(angle), np.sin(angle)
        rotation = np.asarray(
            [[1.0, 0.0, 0.0], [0.0, cosine, -sine], [0.0, sine, cosine]]
        )
        tips[0] = origin + rotation @ vector
        directions[0] = directions[0] @ rotation.T

        # Rotate the thumb target outward early in an inward sweep. A purely
        # palm-plane target can otherwise use up the base/MCP joint range.
        # Mirror the source sweep sense, not physical motor signs. This is a
        # geometric request before IK, never an offset added to motor commands.
        inward = float(np.sign(self._rest[3, 0, 1] - self._rest[1, 0, 1])) * delta
        level = float(np.clip(inward / np.deg2rad(15.0), 0.0, 1.0))
        lift_angle = (self.config.thumb_sweep_lift_rad if self.pose_calibration is None
                      else self.pose_calibration.get("thumb_sweep_lift_rad", self.config.thumb_sweep_lift_rad))
        lift = lift_angle * level * level * (3 - 2 * level)
        if lift > 0:
            base = directions[0, 0]
            plane_length = float(np.linalg.norm(base[1:]))
            elevation = float(np.arctan2(base[0], plane_length))
            # Keep the base direction on its original side of the palm-normal
            # axis; crossing that axis would reverse its palm-plane heading.
            lift = min(lift, max(0.0, np.deg2rad(85.0) - elevation))
            if lift > 0 and plane_length > 1e-5:
                axis = np.asarray([0.0, base[2], -base[1]]) / plane_length
                x, y, z = axis
                skew = np.asarray([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
                rotation = (
                    np.eye(3) + np.sin(lift) * skew
                    + (1 - np.cos(lift)) * (skew @ skew)
                )
                tips[0] = origin + rotation @ (tips[0] - origin)
                directions[0] = directions[0] @ rotation.T

    def save_state(self) -> IKState:
        return IKState(
            self._q.copy(),
            None if self._filtered is None else self._filtered.copy(),
            self.last_cost,
            self.last_mean_error_m,
        )

    def restore_state(self, state: IKState) -> None:
        self._q = state.qpos.copy()
        self._filtered = None if state.filtered is None else state.filtered.copy()
        self.last_cost, self.last_mean_error_m = (
            state.last_cost,
            state.last_mean_error_m,
        )

    def _kinematics(
        self, q: np.ndarray, gradient: bool
    ) -> tuple[np.ndarray, np.ndarray | None]:
        model, data = self.model, self.data
        if gradient:
            # This overload also performs forward kinematics.
            pin.computeJointJacobians(model, data, q)
        else:
            pin.forwardKinematics(model, data, q)
        pin.updateFramePlacements(model, data)
        positions = np.asarray(
            [[data.oMf[int(i)].translation.copy() for i in row] for row in self._ids]
        )
        jacobians = None
        if gradient:
            jacobians = np.asarray(
                [
                    pin.getFrameJacobian(
                        model, data, int(i), pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
                    )[:3].copy()
                    for i in self._ids[:, 3]
                ]
            )
        return positions, jacobians

    def _apply_finger_curl_gain(
        self, directions: np.ndarray, rest_directions: np.ndarray
    ) -> None:
        """Amplify positive finger flexion from the open reference before IK.

        In the pinned model frame flexion rotates forward Z toward palm-normal
        X on both sides. Keep lateral Y and the thumb unchanged. Unwrapping
        along each chain preserves a distal segment that curls past 180 degrees.
        Position and orientation targets use the same operation; final joints
        still come from the bounded objective, including its mesh penalties.
        """
        gains = (np.full(3, self.config.finger_curl_gain) if self.pose_calibration is None
                 else np.asarray(self.pose_calibration["finger_curl_gains"]))
        if np.all(gains == 1.0):
            return
        fingers = directions[1:]
        rest = rest_directions[1:]
        reference = np.arctan2(rest[:, :, 0], rest[:, :, 2])
        delta = np.arctan2(fingers[:, :, 0], fingers[:, :, 2]) - reference
        delta = np.unwrap(np.arctan2(np.sin(delta), np.cos(delta)), axis=1)
        angle = reference + np.where(
            delta > 0, gains[:, None] * delta, delta
        )
        radius = np.hypot(fingers[:, :, 0], fingers[:, :, 2])
        fingers[:, :, 0] = radius * np.sin(angle)
        fingers[:, :, 2] = radius * np.cos(angle)

    def _targets(
        self, keypoints: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        points = np.asarray(keypoints, dtype=np.float64)
        if points.shape != (21, 3) or not np.all(np.isfinite(points)):
            raise ValueError("IK requires finite 21x3 landmarks in metres")
        bones = np.diff(points[_SOURCE_CHAINS], axis=1)
        lengths = np.linalg.norm(bones, axis=2)
        if np.any(lengths < 1e-5):
            raise ValueError("IK source contains a collapsed finger bone")
        position_directions = np.einsum(
            "fsij,fsj->fsi", self._reference_rotations, bones / lengths[:, :, None]
        )
        directions = np.einsum(
            "fsij,fsj->fsi", self._direction_rotations, bones / lengths[:, :, None]
        )
        self._apply_finger_curl_gain(
            position_directions, np.diff(self._rest, axis=1) / self._lengths[:, :, None]
        )
        self._apply_finger_curl_gain(directions, self._rest_directions)
        # A single length is used for each robot segment. The separate surface
        # objective handles pinch because source and robot proportions differ.
        tips = self._rest[:, 0] + np.sum(
            position_directions * self._lengths[:, :, None], axis=1
        )
        self._align_thumb_sweep(points, tips, directions)
        # Keep the captured open pose at this hand's exact native zero tip.
        tips[0] += self._thumb_target_offset
        human_gaps = np.linalg.norm(
            points[_SOURCE_CHAINS[1:, -1]] - points[_SOURCE_CHAINS[0, -1]], axis=1
        )
        c = self.config
        close, far = c.pinch_close_m, c.pinch_far_m
        if self.pose_calibration is not None:
            close = np.asarray(self.pose_calibration["pinch_close_m"])
            far = np.asarray(self.pose_calibration["pinch_far_m"])
        activation = np.clip(
            (far - human_gaps) / (far - close), 0, 1
        )
        activation = activation * activation * (3 - 2 * activation)
        if self.pose_calibration is not None:
            from .calibration import pinch_confidence
            activation *= pinch_confidence(points, self.pose_calibration)
        palm_blend = c.thumb_palm_width_blend if self.pose_calibration is None else 1.0
        if palm_blend > 0:
            if self._open_thumb_tip_y is None or self._thumb_palm_scale is None:
                raise RuntimeError("thumb palm mapping requires an open reference")
            # Preserve transverse thumb travel relative to palm width. Rotating
            # source bones onto the robot's outward-pointing open thumb can
            # otherwise compress across-palm motion into distal finger curl.
            # The captured open pose stays exactly at the native zero tip.
            lateral_target = self._rest[0, 3, 1] + self._thumb_palm_scale * (
                points[4, 1] - self._open_thumb_tip_y
            )
            blend = palm_blend * (1 - float(np.max(activation)))
            tips[0, 1] += blend * (lateral_target - tips[0, 1])
        # Shared scale preserves source relative distances. Learned calibration
        # may later change close/far thresholds, never impose fixed joint poses.
        scale = float(np.median(self._lengths.sum(1) / lengths.sum(1)))
        target_gaps = (
            np.maximum(human_gaps - close, 0) * scale + c.collision_margin_m
        )
        return tips, directions, activation, target_gaps

    def _objective(
        self, q: np.ndarray, gradient: np.ndarray, targets: tuple, previous: np.ndarray,
        *, linearization: tuple[list[np.ndarray], list[np.ndarray]] | None = None,
    ) -> float:
        tips, directions, activation, target_gaps = targets
        want_grad = gradient.size > 0
        p, j = self._kinematics(q, want_grad)
        grad = np.zeros(16)
        cost = 0.0
        c = self.config

        def add(error, jac, weight):
            nonlocal cost, grad
            cost += weight * float(np.sum(error * error))
            if linearization is not None:
                scale = np.sqrt(weight)
                linearization[0].append(np.asarray(error).reshape(-1) * scale)
                linearization[1].append(np.asarray(jac).reshape(-1, 16) * scale)
            if want_grad:
                grad += 2 * weight * np.einsum("...i,...ij->j", error, jac)

        # Soften absolute hand shape continuously for participating fingers.
        participation = np.r_[np.max(activation), activation]
        position_weights = c.position_weight * (1 - 0.85 * participation) / 4
        # Free sweep prioritizes reaching across the palm. Restore the normal
        # thumb-direction penalty continuously as surface pinch activates.
        thumb_direction_scale = c.thumb_free_direction_scale + (
            1 - c.thumb_free_direction_scale
        ) * participation[0]
        units = np.asarray(
            [
                [
                    self.data.oMf[int(fid)].rotation
                    @ self._local_directions[f, segment]
                    for segment, fid in enumerate(row)
                ]
                for f, row in enumerate(self._direction_ids)
            ]
        )
        direction_jacobians = None
        if want_grad:
            angular = np.asarray(
                [
                    pin.getFrameJacobian(
                        self.model, self.data, int(fid),
                        pin.ReferenceFrame.LOCAL_WORLD_ALIGNED,
                    )[3:]
                    for fid in self._direction_ids.flat
                ]
            ).reshape(4, 3, 3, 16)
            # Batch the 12 cross products with a stable accumulation order.
            direction_jacobians = np.cross(
                angular.transpose(0, 1, 3, 2), units[:, :, None, :]
            ).transpose(0, 1, 3, 2)
        for f in range(4):
            add(
                (p[f, 3] - tips[f]) / c.position_tolerance_m,
                None if j is None else j[f] / c.position_tolerance_m,
                position_weights[f],
            )
            for segment in range(3):
                add(
                    units[f, segment] - directions[f, segment],
                    (
                        None if direction_jacobians is None
                        else direction_jacobians[f, segment]
                    ),
                    self._direction_weights[f, segment]
                    * (thumb_direction_scale if f == 0 else 1.0),
                )

        self._geometry.update(q)
        if np.any(activation > 0):
            thumb_normal, thumb_jac = self._geometry.pad_normal("th", want_grad)
        for i, (a, b) in enumerate(self._geometry.pinch_pairs):
            if activation[i] <= 0:
                continue
            distance, djac = self._geometry.distance(a, b, 1.0, want_grad)
            error = (distance - target_gaps[i]) / c.pinch_tolerance_m
            add(
                np.asarray([error]),
                np.asarray([djac / c.pinch_tolerance_m]),
                c.pinch_weight * (c.ring_pinch_multiplier if i == 2 else 1.0)
                * activation[i],
            )
            normal, normal_jac = self._geometry.pad_normal(
                ("if", "mf", "rf")[i], want_grad
            )
            add(
                thumb_normal + normal,
                thumb_jac + normal_jac,
                c.pad_opposition_weight * activation[i],
            )
        if c.collision_weight > 0:
            cutoff = max(c.collision_margin_m, c.palm_clearance_m)
            for a, b in self._geometry.nearby_clearance_pairs(cutoff):
                margin = (c.palm_clearance_m if (a, b) in self._geometry.palm_pairs
                          else c.collision_margin_m)
                distance, djac = self._geometry.distance(
                    a, b, margin + 0.001, want_grad,
                    gradient_cutoff=margin,
                )
                if distance < margin:
                    error = (margin - distance) / c.collision_tolerance_m
                    add(
                        np.asarray([error]),
                        np.asarray([-djac / c.collision_tolerance_m]),
                        c.collision_weight,
                    )
        add(q - previous, self._identity, c.temporal_weight)
        add(q, self._identity, c.posture_weight)
        if not np.isfinite(cost) or not np.all(np.isfinite(grad)):
            raise RuntimeError("IK objective became non-finite")
        if want_grad:
            gradient[:] = grad
        return float(cost)

    def _linearize(self, q: np.ndarray, targets: tuple, previous: np.ndarray):
        residuals, jacobians = [], []
        cost = self._objective(
            q, np.empty(16), targets, previous,
            linearization=(residuals, jacobians),
        )
        return cost, np.concatenate(residuals), np.vstack(jacobians)

    def _gauss_newton(self, targets: tuple, previous: np.ndarray, started: float):
        """Bounded damped least squares on the full IK residuals.

        Warm-start each frame and accept only decreases in the full nonlinear
        objective. The time budget stops new iterations; it cannot preempt a
        geometry evaluation or OS scheduling. Session freshness still governs
        whether the resulting command may be published.
        """
        q = previous.copy()
        damping = 1e-3
        cost, residual, jacobian = self._linearize(q, targets, previous)
        for _ in range(int(self.config.max_iterations)):
            if (time.perf_counter() - started) * 1000 >= self.config.max_solve_time_ms:
                break
            hessian = jacobian.T @ jacobian
            diagonal = np.maximum(np.diag(hessian), 1.0)
            step = _bounded_quadratic_step(
                hessian + damping * np.diag(diagonal), jacobian.T @ residual,
                np.maximum(self._lower - q, -self.config.max_step_rad),
                np.minimum(self._upper - q, self.config.max_step_rad),
            )
            candidate = np.clip(q + step, self._lower, self._upper)
            # Do not use a penetrating intermediate solve to reach a clear
            # final pinch over subsequent frames. Backtrack within this solve
            # so a safe starting pose remains a usable warm start.
            clear = False
            for fraction in (1.0, 0.5, 0.25, 0.125, 0.0625):
                candidate = np.clip(q + fraction * step, self._lower, self._upper)
                self._geometry.update(candidate)
                if all(self._geometry.distance(a, b, 0.001, False)[0] >= 0
                       for a, b in self._geometry.palm_pairs):
                    clear = True
                    break
            if not clear:
                damping = min(damping * 10.0, 1e6)
                continue
            if np.linalg.norm(candidate - q) < 1e-6:
                break
            if (time.perf_counter() - started) * 1000 >= self.config.max_solve_time_ms:
                break
            candidate_cost, candidate_residual, candidate_jacobian = self._linearize(
                candidate, targets, previous
            )
            if candidate_cost < cost:
                q, cost = candidate, candidate_cost
                residual, jacobian = candidate_residual, candidate_jacobian
                damping = max(damping * 0.3, 1e-7)
            else:
                damping = min(damping * 10.0, 1e6)
        return q, cost

    def solve(
        self, keypoints: np.ndarray, *, wrist_orientation_xyzw: np.ndarray | None = None
    ) -> np.ndarray:
        started = time.perf_counter()
        targets = self._targets(keypoints)
        previous = self._q.copy()
        q, cost = self._gauss_newton(targets, previous, started)
        if not np.all(np.isfinite(q)) or not np.isfinite(cost):
            raise RuntimeError("constrained IK failed")
        q = np.clip(q, self._lower, self._upper)
        alpha = self.config.low_pass_alpha
        filtered = (
            q.copy()
            if self._filtered is None
            else self._filtered + alpha * (q - self._filtered)
        )
        # Joint-space filtering can cut through the palm even when the solved
        # endpoint is clear. Project a small smoothing error outward using the
        # distance Jacobian, without changing any other finger. Corrections
        # remain bounded; a pose that cannot be made clear is still rejected.
        for _ in range(4):
            adjusted = False
            for a, b in sorted(self._geometry.palm_pairs):
                self._geometry.update(filtered)
                distance, derivative = self._geometry.distance(a, b, 0.001, True)
                clearance = min(self.config.palm_clearance_m, 0.0005)
                if distance >= clearance:
                    continue
                squared_norm = float(derivative @ derivative)
                if squared_norm < 1e-12:
                    continue
                correction = derivative * ((clearance - distance) / squared_norm)
                correction *= min(1.0, 0.05 / max(np.linalg.norm(correction), 1e-12))
                filtered = np.clip(filtered + correction, self._lower, self._upper)
                adjusted = True
            if not adjusted:
                break
        self._geometry.update(filtered)
        for a, b in self._geometry.palm_pairs:
            distance, _ = self._geometry.distance(a, b, 0.001, False)
            if distance < 0:
                raise RuntimeError("filtered thumb pose intersects the palm; command rejected")
        # The solver acceptance residual belongs to its candidate, before the
        # output EMA. Scoring the EMA here rejects every frame of a large pose
        # change and rolls the filter back forever. Replay evaluation separately
        # measures emitted-pose tracking, contact and clearance.
        actual, _ = self._kinematics(q, False)
        self.last_mean_error_m = float(
            np.mean(np.linalg.norm(actual[:, 3] - targets[0], axis=1))
        )
        self.last_cost = float(cost)
        self._q = q.copy()
        self._filtered = filtered.copy()
        return filtered
