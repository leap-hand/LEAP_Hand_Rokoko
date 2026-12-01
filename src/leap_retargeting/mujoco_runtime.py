from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .contracts import LEAP_V1_MOTOR_IDS, limits_for_side, validate_motor_command
from .rokoko.smartglove import HandSide

MENAGERIE_COMMIT = "da76818e269b82289eba39808e2fb91d679d6994"
DEFAULT_MENAGERIE_LEAP_HAND = Path(__file__).resolve().parent / "mujoco/leap_hand"

# The retargeter emits physical motor-ID order. Menagerie uses semantic joint
# names, so keep the mapping explicit and reviewable. Finger motor order is
# rotation, MCP flexion, PIP, DIP. Thumb motor 12 is CMC and motor 13 is axial
# on both hands; only the left CMC axis has an opposite MuJoCo sign.
_MJCF_JOINT_BY_MOTOR = {
    HandSide.LEFT: (
        "if_rot",
        "if_mcp",
        "if_pip",
        "if_dip",
        "mf_rot",
        "mf_mcp",
        "mf_pip",
        "mf_dip",
        "rf_rot",
        "rf_mcp",
        "rf_pip",
        "rf_dip",
        "th_cmc",
        "th_axl",
        "th_mcp",
        "th_ipl",
    ),
    HandSide.RIGHT: (
        "if_rot",
        "if_mcp",
        "if_pip",
        "if_dip",
        "mf_rot",
        "mf_mcp",
        "mf_pip",
        "mf_dip",
        "rf_rot",
        "rf_mcp",
        "rf_pip",
        "rf_dip",
        "th_cmc",
        "th_axl",
        "th_mcp",
        "th_ipl",
    ),
}

# Motor 12 in the canonical left URDF turns about the opposite parent-frame
# axis from Menagerie's th_cmc. All other motor/model axes agree.
_MJCF_POSITION_SIGN = {
    HandSide.LEFT: np.asarray(
        [1.0] * 12 + [-1.0, 1.0, 1.0, 1.0],
        dtype=np.float64,
    ),
    HandSide.RIGHT: np.ones(16, dtype=np.float64),
}


@dataclass(frozen=True)
class SimulatedHandState:
    """One model-space joint snapshot in physical motor-ID order."""

    side: HandSide
    positions_rad: np.ndarray


def default_menagerie_leap_hand_directory() -> Path:
    """Return the bundled, pinned MuJoCo Menagerie LEAP asset directory."""

    configured = os.environ.get("MUJOCO_MENAGERIE_LEAP_HAND")
    return Path(configured).expanduser() if configured else DEFAULT_MENAGERIE_LEAP_HAND


def _load_display_spec(mujoco, directory: Path, side: HandSide):
    source = directory / f"{side.value}_hand.xml"
    if not source.is_file():
        raise FileNotFoundError(
            f"MuJoCo Menagerie {side.value} LEAP model is missing: {source}"
        )
    try:
        spec = mujoco.MjSpec.from_file(str(source))
    except Exception as exc:
        raise ValueError(
            f"MuJoCo could not load the {side.value} Menagerie LEAP model: {exc}"
        ) from exc

    # Keep only the official mesh visuals and white tip meshes. Removing named
    # collision proxies prevents boxes from being drawn over the hand.
    for geom in list(spec.geoms):
        if "collision" in geom.name:
            spec.delete(geom)
    for actuator in list(spec.actuators):
        spec.delete(actuator)
    for sensor in list(spec.sensors):
        spec.delete(sensor)

    limits = limits_for_side(side)
    signs = _MJCF_POSITION_SIGN[side]
    for motor_id, joint_name in enumerate(_MJCF_JOINT_BY_MOTOR[side]):
        joint = spec.joint(joint_name)
        if joint is None:
            raise ValueError(
                f"{side.value} Menagerie model is missing joint {joint_name}"
            )
        transformed = limits[motor_id] * signs[motor_id]
        joint.range = np.sort(transformed)
    return spec


class BimanualMujocoRuntime:
    """Render native black-and-white left/right LEAP v1 MJCF models.

    The bundled pinned MuJoCo Menagerie models are stripped to their native
    mesh visuals, prefixed by side, and attached to a single scene. This class
    has no serial, actuator transport, or torque path.
    """

    def __init__(self, menagerie_directory: str | Path | None = None) -> None:
        try:
            import mujoco
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError(
                "MuJoCo is required for leap-v1-sim; install the 'sim' extra"
            ) from exc

        directory = (
            (
                Path(menagerie_directory)
                if menagerie_directory is not None
                else default_menagerie_leap_hand_directory()
            )
            .expanduser()
            .resolve()
        )
        if not directory.is_dir():
            raise FileNotFoundError(
                "MuJoCo Menagerie LEAP directory does not exist: "
                f"{directory}; set MUJOCO_MENAGERIE_LEAP_HAND or pass "
                "--menagerie-dir"
            )

        self._mujoco = mujoco
        self.menagerie_directory = directory
        hand_specs = {
            side: _load_display_spec(mujoco, directory, side) for side in HandSide
        }

        scene = mujoco.MjSpec()
        scene.modelname = "LEAP Hand v1 bimanual Rokoko preview"
        scene.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        scene.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        scene.option.impratio = 100.0
        # This executable is a kinematic retargeting preview. Make that contract
        # explicit in the compiled model as well as in set_command(): contacts,
        # constraints, gravity, and actuation cannot influence the displayed
        # qpos even if a future visual asset carries collision metadata.
        scene.option.disableflags = int(
            mujoco.mjtDisableBit.mjDSBL_CONTACT
            | mujoco.mjtDisableBit.mjDSBL_CONSTRAINT
            | mujoco.mjtDisableBit.mjDSBL_GRAVITY
            | mujoco.mjtDisableBit.mjDSBL_ACTUATION
        )
        scene.visual.headlight.active = 1
        scene.visual.headlight.diffuse = [0.8, 0.8, 0.8]
        scene.visual.headlight.ambient = [0.35, 0.35, 0.35]
        scene.visual.headlight.specular = [0.1, 0.1, 0.1]

        left_mount = scene.worldbody.add_frame(
            name="left_mount",
            pos=[-0.16, 0.0, 0.0],
            quat=[0.7071067811865476, 0.0, 0.0, 0.7071067811865475],
        )
        right_mount = scene.worldbody.add_frame(
            name="right_mount",
            # The right-hand display mesh is 75.6 mm toward screen-up from
            # the left mesh at the same palm pose; align the visible palms.
            pos=[0.16, -0.0756, 0.0],
            quat=[0.7071067811865476, 0.0, 0.0, 0.7071067811865475],
        )
        scene.attach(hand_specs[HandSide.LEFT], prefix="left_", frame=left_mount)
        scene.attach(hand_specs[HandSide.RIGHT], prefix="right_", frame=right_mount)
        scene.worldbody.add_geom(
            name="studio_floor",
            type=mujoco.mjtGeom.mjGEOM_PLANE,
            pos=[0.0, 0.0, -0.01],
            size=[1.0, 1.0, 0.01],
            rgba=[0.18, 0.22, 0.28, 1.0],
            contype=0,
            conaffinity=0,
            group=2,
        )
        scene.worldbody.add_light(
            name="studio_key",
            pos=[0.0, -0.4, 0.8],
            dir=[0.0, 0.2, -1.0],
            type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
            diffuse=[0.8, 0.8, 0.8],
            ambient=[0.15, 0.15, 0.15],
            specular=[0.1, 0.1, 0.1],
            castshadow=1,
        )
        try:
            self.model = scene.compile()
        except Exception as exc:
            raise ValueError(
                f"MuJoCo could not compile the bimanual LEAP scene: {exc}"
            ) from exc

        self.data = mujoco.MjData(self.model)
        self._qpos_addresses: dict[HandSide, np.ndarray] = {}
        self._validate_and_index_model()
        self.reset()

    def _validate_and_index_model(self) -> None:
        mujoco = self._mujoco
        if self.model.nq != 32 or self.model.nv != 32:
            raise ValueError(
                "bimanual LEAP model must have nq=nv=32, got "
                f"nq={self.model.nq}, nv={self.model.nv}"
            )
        for side in HandSide:
            addresses: list[int] = []
            expected_limits = limits_for_side(side)
            signs = _MJCF_POSITION_SIGN[side]
            for motor_id, semantic_name in enumerate(_MJCF_JOINT_BY_MOTOR[side]):
                name = f"{side.value}_{semantic_name}"
                joint_id = int(
                    mujoco.mj_name2id(
                        self.model,
                        mujoco.mjtObj.mjOBJ_JOINT,
                        name,
                    )
                )
                if joint_id < 0:
                    raise ValueError(f"LEAP MuJoCo model is missing joint {name}")
                if int(self.model.jnt_type[joint_id]) != int(
                    mujoco.mjtJoint.mjJNT_HINGE
                ):
                    raise ValueError(f"LEAP MuJoCo joint {name} must be a hinge")
                transformed = np.sort(expected_limits[motor_id] * signs[motor_id])
                actual_limit = np.asarray(
                    self.model.jnt_range[joint_id],
                    dtype=np.float64,
                )
                if not np.allclose(actual_limit, transformed, atol=1e-9):
                    raise ValueError(
                        f"LEAP MuJoCo joint {name} range {actual_limit.tolist()} "
                        f"does not match transformed motor {motor_id} limits "
                        f"{transformed.tolist()}"
                    )
                addresses.append(int(self.model.jnt_qposadr[joint_id]))
            if len(set(addresses)) != len(LEAP_V1_MOTOR_IDS):
                raise ValueError(f"{side.value} MuJoCo qpos mapping is not one-to-one")
            self._qpos_addresses[side] = np.asarray(addresses, dtype=np.int64)

    def reset(self) -> None:
        """Reset both virtual hands to the controller-neutral zero pose."""

        self._mujoco.mj_resetData(self.model, self.data)
        self._mujoco.mj_forward(self.model, self.data)

    def set_command(
        self,
        side: HandSide | str,
        positions_rad: np.ndarray,
    ) -> None:
        """Apply one finite, limit-checked 16-joint retargeting command."""

        parsed = HandSide.parse(side)
        positions = validate_motor_command(positions_rad, parsed)
        self.data.qpos[self._qpos_addresses[parsed]] = (
            positions * _MJCF_POSITION_SIGN[parsed]
        )
        self.data.qvel[:] = 0.0
        self._mujoco.mj_forward(self.model, self.data)

    def state(self, side: HandSide | str) -> SimulatedHandState:
        """Return a defensive motor-space snapshot for one virtual hand."""

        parsed = HandSide.parse(side)
        positions = (
            np.asarray(
                self.data.qpos[self._qpos_addresses[parsed]],
                dtype=np.float64,
            )
            * _MJCF_POSITION_SIGN[parsed]
        )
        return SimulatedHandState(side=parsed, positions_rad=positions.copy())


__all__ = [
    "BimanualMujocoRuntime",
    "MENAGERIE_COMMIT",
    "SimulatedHandState",
    "default_menagerie_leap_hand_directory",
]
