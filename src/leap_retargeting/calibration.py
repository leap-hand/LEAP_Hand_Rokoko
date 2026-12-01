from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
from statistics import median
import subprocess
import sys
import tempfile
import time

import numpy as np

from .contracts import validate_keypoints, validate_open_hand_calibration
from .rokoko.keypoints import PalmFrameNormalizer
from .rokoko.smartglove import HandSide


# Persisted identifiers stay stable so existing recordings and profiles load.
CAPTURE_SCHEMA = "leap_hybrid_pose_captures"
PROFILE_SCHEMA = "leap_hybrid_pose_profile"

LEGACY_POSES = ("open", "fist", "thumb_middle", "thumb_across", "thumb_across_curled",
                "pinch_index", "pinch_middle", "pinch_ring")
PINCH_POSES = ("pinch_index", "pinch_middle", "pinch_ring")
POSES = ("open", "fist", "thumb_across_curled", *PINCH_POSES, "thumb_across")
CHAINS = np.array([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]])

POSE_INSTRUCTIONS = (
    ("open", "Open all fingers fully and spread the thumb outward."),
    ("fist", "Make a comfortable closed fist."),
    ("thumb_across_curled", "Curl the other fingers; sweep the thumb fully across the palm as far as comfortable."),
    ("pinch_index", "Touch the thumb pad to the index fingertip."),
    ("pinch_middle", "Touch the thumb pad to the middle fingertip."),
    ("pinch_ring", "Touch the thumb pad to the ring fingertip."),
    ("thumb_across", "Keep the other fingers straight; sweep the thumb fully across the palm as far as comfortable."),
)
FRESHNESS_S = 0.15


def model_points(points, side):
    from .retarget import _model_keypoints
    return _model_keypoints(PalmFrameNormalizer().normalize(validate_keypoints(points), side), side)


def model_hash(side):
    path = Path(__file__).parent / "urdf" / f"leap_v1_{HandSide.parse(side).value}.urdf"
    return hashlib.sha256(path.read_bytes()).hexdigest()


def features(points):
    """Per-finger distance, extension and thumb elevation, in a palm frame."""
    width = np.linalg.norm(points[5] - points[17])
    if width < .02:
        raise ValueError("invalid palm width")
    chains = points[CHAINS[1:]]
    lengths = np.linalg.norm(np.diff(chains, axis=1), axis=2).sum(1)
    if np.any(lengths < .02):
        raise ValueError("invalid finger lengths")
    extension = np.linalg.norm(chains[:, -1] - chains[:, 0], axis=1) / lengths
    gaps = np.linalg.norm(points[[8, 12, 16]] - points[4], axis=1)
    return np.column_stack((gaps / width, extension, np.repeat(points[4, 0] / width, 3)))


def pinch_confidence(points, profile):
    """Continuous similarity to captured pinch versus captured non-pinch poses."""
    prototypes = np.asarray(profile["pose_features"], dtype=float)
    scales = np.maximum(np.ptp(prototypes, axis=0), [.15, .1, .15])
    distances = np.sum(((prototypes - features(points)[None]) / scales[None]) ** 2, axis=2)
    probability = []
    for finger in range(3):
        names = profile.get("pose_names", LEGACY_POSES if len(prototypes) == 8 else POSES)
        positive = list(names).index(PINCH_POSES[finger])
        negative_distance = np.min(np.delete(distances[:, finger], positive))
        margin = 8 * (negative_distance - distances[positive, finger])
        probability.append(1 / (1 + np.exp(-np.clip(margin, -50, 50))))
    return np.asarray(probability)


def fit_thumb_workspace(profile, poses, config_path):
    """Fit sweep gain/elevation to a front-of-palm geometric endpoint.

    A human fingertip at the palm plane must clear the robot's thick palm.
    Calibrating the metacarpal heading alone ignores both that thickness and
    the remaining two thumb segments; it can send the tip behind the palm.
    This small bounded search fits targets, never sends robot commands.
    """
    from .retarget import LeapV1Retargeter
    solver = LeapV1Retargeter(side=profile["side"], retarget_config_path=config_path)
    try:
        solver.calibrate(np.asarray(profile["reference_points_m"]))
        optimizer = solver._optimizer
        optimizer.pose_calibration = profile
        optimizer._open_thumb_tip_y = float(poses["open"][4, 1])
        optimizer._thumb_palm_scale = profile["thumb_lateral_scale"]
        geometry = optimizer._geometry
        geometry.update(np.zeros(16))
        model, data = geometry.model, geometry.data
        side = profile["side"]
        geom_id = model.geom(f"{side}_palm_visual").id
        mesh_id = model.geom_dataid[geom_id]
        start = model.mesh_vertadr[mesh_id]
        vertices = model.mesh_vert[start:start + model.mesh_vertnum[mesh_id]]
        world = vertices @ data.geom_xmat[geom_id].reshape(3, 3).T + data.geom_xpos[geom_id]
        body = model.body(f"{side}_palm").id
        local = (world - data.xpos[body]) @ data.xmat[body].reshape(3, 3)
        palm = optimizer.data.oMf[optimizer._link_index("palm_lower_left" if side == "left" else "palm_lower")]
        model_vertices = local @ palm.rotation.T + palm.translation
        goal = optimizer._rest[3, 0].copy()
        goal[0] = (float(model_vertices[:, 0].max())
                   + float(model.geom_rbound[geometry.geometry["th"][0]])
                   + optimizer.config.palm_clearance_m)
        best = None
        for gain in np.linspace(.5, 2.5, 25):
            for lift in np.linspace(0, np.pi / 4, 21):
                profile["thumb_sweep_gain"] = float(gain)
                profile["thumb_sweep_lift_rad"] = float(lift)
                tip = optimizer._targets(poses["thumb_across"])[0][0]
                error = float(np.linalg.norm(tip - goal))
                if best is None or error < best[0]:
                    best = (error, float(gain), float(lift), tip.copy())
        error, gain, lift, tip = best
        if error > .035:
            raise ValueError(f"thumb sweep mapping is {error * 1000:.1f} mm from the robot workspace endpoint; inspect captures")
        profile["thumb_sweep_gain"] = gain
        profile["thumb_sweep_lift_rad"] = lift
        profile["diagnostics"]["thumb_workspace_fit"] = {
            "geometric_goal_m": goal.tolist(), "mapped_target_m": tip.tolist(),
            "target_error_mm": error * 1000,
            "note": "Target fit only; bounded IK and observed motion need separate review",
        }
    finally:
        solver.close()


def fit_capture(payload):
    """Fit measured ranges; leave all objective weights and joint limits intact."""
    from .retarget import LeapV1Retargeter
    if payload.get("schema") != CAPTURE_SCHEMA or payload.get("version") != 1:
        raise ValueError("unsupported pose capture schema")
    side = HandSide.parse(payload["side"])
    identifier = payload["device_id"]
    if type(identifier) is not int or not 0 <= identifier <= 0xFFFFFFFF:
        raise ValueError("invalid glove identity")
    representatives, poses, diagnostics = {}, {}, {}
    for name in POSES:
        record = payload["poses"][name]
        raw = np.asarray(record["samples_m"], dtype=float)
        if raw.ndim != 3 or raw.shape[1:] != (21, 3) or not 30 <= len(raw) <= 500:
            raise ValueError(f"{name}: need 30–500 actual source frames")
        shapes = np.array([model_points(p, side) for p in raw])
        center = np.median(shapes, axis=0)
        rms = np.sqrt(np.mean(np.sum((shapes - center) ** 2, axis=2), axis=1))
        spread = float(np.percentile(rms, 95))
        if spread > .003:
            raise ValueError(f"{name}: pose varied {spread * 1000:.1f} mm; recapture steadily")
        selected = int(np.argmin(rms))
        representatives[name] = validate_keypoints(raw[selected])
        poses[name] = shapes[selected]
        diagnostics[name] = {"frames": len(raw)}
    validate_open_hand_calibration(representatives["open"])
    config_path = Path(__file__).parents[1] / "leap_teleop/config/leap_retargeter" / f"{side.value}.yaml"
    solver = LeapV1Retargeter(side=side, retarget_config_path=config_path)
    try:
        solver.calibrate(representatives["open"])
        optimizer = solver._optimizer
        rest = optimizer._rest
        heading = optimizer._palm_heading
        def wrap(x):
            return float(np.arctan2(np.sin(x), np.cos(x)))
        source_delta = wrap(heading(poses["thumb_across"][2] - poses["thumb_across"][1])
                            - heading(poses["open"][2] - poses["open"][1]))
        if abs(source_delta) < np.deg2rad(12):
            raise ValueError("thumb_across: less than 12 degrees of measured base sweep")
        target_delta = wrap(heading(rest[3, 0] - rest[0, 0])
                            - heading(optimizer._target_rest[0, 1] - rest[0, 0]))
        gain = target_delta / source_delta
        lateral_delta = poses["thumb_across"][4, 1] - poses["open"][4, 1]
        if abs(lateral_delta) < .015 or gain <= 0:
            raise ValueError("thumb_across: inconsistent or insufficient across-palm travel")
        lateral_scale = (rest[3, 0, 1] - rest[0, 3, 1]) / lateral_delta
        if not .1 <= lateral_scale <= 6:
            raise ValueError("thumb sweep lateral scale is implausible; inspect source mapping")
        bones = np.diff(poses["fist"][CHAINS], axis=1)
        directions = np.einsum("fsij,fsj->fsi", optimizer._direction_rotations,
                               bones / np.linalg.norm(bones, axis=2)[..., None])
        angles = np.unwrap(np.arctan2(directions[1:, :, 0], directions[1:, :, 2]), axis=1)
        closed_angles = angles[:, -1]
        if np.any(closed_angles < .5):
            raise ValueError("fist: insufficient measured finger curl")
        gains = np.clip(np.pi / closed_angles, .5, 2)
    finally:
        solver.close()
    close = np.array([np.linalg.norm(poses[name][tip] - poses[name][4])
                      for name, tip in zip(PINCH_POSES, (8, 12, 16))])
    if np.any(close > .045):
        raise ValueError("pinch fingertips are more than 45 mm apart in the source; inspect glove solve")
    profile = {
        "schema": PROFILE_SCHEMA, "version": 1,
        "side": side.value, "device_id": identifier, "urdf_sha256": model_hash(side),
        "reference_points_m": representatives["open"].tolist(),
        "thumb_sweep_gain": float(np.clip(gain, .5, 2.5)),
        "thumb_lateral_scale": float(lateral_scale),
        "finger_curl_gains": gains.tolist(),
        "pinch_close_m": np.clip(close + .002, .003, .047).tolist(),
        "pinch_far_m": np.clip(close + .022, .023, .067).tolist(),
        "pose_names": list(POSES),
        "pose_features": [features(poses[name]).tolist() for name in POSES],
        "diagnostics": diagnostics,
        "conventions": "closed distal flexion pi radians; across thumb lateral target at ring MCP; existing joint limits",
        "review_required": True,
    }
    profile["diagnostics"]["ranges"] = {
        "thumb_sweep_deg": float(np.degrees(source_delta)),
        "unclipped_thumb_gain": float(gain),
        "unclipped_finger_gains": (np.pi / closed_angles).tolist(),
        "pinch_confidence_at_capture": [float(pinch_confidence(poses[n], profile)[i])
                                        for i, n in enumerate(PINCH_POSES)],
    }
    confidence = profile["diagnostics"]["ranges"]["pinch_confidence_at_capture"]
    if min(confidence) < .75:
        raise ValueError("pinch and non-pinch captures are not distinct enough in the glove data; "
                         "inspect/repeat the ambiguous poses; captures remain saved")
    fit_thumb_workspace(profile, poses, config_path)
    return profile


def load_profile(path, side, device_id=None):
    profile = json.loads(Path(path).read_text())
    if profile.get("schema") != PROFILE_SCHEMA or profile.get("version") != 1:
        raise ValueError("unsupported calibration profile format")
    if profile.get("side") != HandSide.parse(side).value or profile.get("urdf_sha256") != model_hash(side):
        raise ValueError("Calibration profile side or robot model does not match")
    if type(profile.get("device_id")) is not int or not 0 <= profile["device_id"] <= 0xFFFFFFFF:
        raise ValueError("invalid profile glove identity")
    if device_id is not None and profile["device_id"] != device_id:
        raise ValueError("Calibration profile glove ID does not match")
    names = profile.get("pose_names", LEGACY_POSES if len(profile.get("pose_features", [])) == 8 else POSES)
    if tuple(names) not in (POSES, LEGACY_POSES):
        raise ValueError("invalid profile pose names")
    profile["pose_names"] = list(names)
    validate_open_hand_calibration(profile["reference_points_m"])
    for key, shape, low, high in (
        ("thumb_sweep_gain", (), .5, 2.5), ("thumb_lateral_scale", (), .1, 6),
        ("finger_curl_gains", (3,), .5, 2), ("pinch_close_m", (3,), .003, .047),
        ("pinch_far_m", (3,), .023, .067), ("pose_features", (len(names), 3, 3), -10, 10),
    ):
        value = np.asarray(profile[key], dtype=float)
        if value.shape != shape or not np.all(np.isfinite(value)) or np.any(value < low) or np.any(value > high):
            raise ValueError(f"invalid profile {key}")
    if np.any(np.asarray(profile["pinch_far_m"]) <= np.asarray(profile["pinch_close_m"])):
        raise ValueError("pinch far thresholds must exceed close thresholds")
    if "thumb_sweep_lift_rad" in profile:
        lift = profile["thumb_sweep_lift_rad"]
        if not isinstance(lift, (int, float)) or not np.isfinite(lift) or not 0 <= lift <= np.pi / 4:
            raise ValueError("invalid profile thumb_sweep_lift_rad")
    return profile


def fit_file(captures_path, profile_path):
    output = Path(profile_path).expanduser()
    profile = fit_capture(json.loads(Path(captures_path).read_text()))
    output.parent.mkdir(parents=True, exist_ok=True)
    with os.fdopen(os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as stream:
        json.dump(profile, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return profile


def fit_main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captures", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        profile = fit_file(args.captures, args.output)
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(1, f"Calibration not saved: {exc}\n")
    print(f"Saved {profile['side']} calibration profile to {args.output}; simulation review required")


def _integer(minimum: int, maximum: int):
    def parse(value: str) -> int:
        try:
            number = int(value)
        except ValueError as exc:
            raise argparse.ArgumentTypeError("expected an integer") from exc
        if not minimum <= number <= maximum:
            raise argparse.ArgumentTypeError(f"must be in [{minimum}, {maximum}]")
        return number
    return parse


def _seconds(minimum: float, maximum: float):
    def parse(value: str) -> float:
        try:
            number = float(value)
        except ValueError as exc:
            raise argparse.ArgumentTypeError("expected seconds") from exc
        if not math.isfinite(number) or not minimum <= number <= maximum:
            raise argparse.ArgumentTypeError(f"must be finite and in [{minimum}, {maximum}]")
        return number
    return parse


def _topic_prefix(value: str) -> str:
    prefix = value.strip("/")
    if not prefix or any(
        re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", part) is None
        or "__" in part
        for part in prefix.split("/")
    ):
        raise argparse.ArgumentTypeError("expected a nonempty ROS namespace, e.g. rokoko")
    return prefix


def _capture_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", required=True, choices=("left", "right"))
    parser.add_argument("--device-id", required=True, type=_integer(0, 0xFFFFFFFF))
    parser.add_argument("--output", required=True, type=Path, help="new JSON file; parent must exist")
    parser.add_argument("--profile-output", type=Path, default=None,
                        help="optionally fit a profile to this new path after all poses are saved")
    parser.add_argument("--topic-prefix", type=_topic_prefix, default="rokoko")
    parser.add_argument("--frames", type=_integer(30, 500), default=60,
                        help="unique fresh frames per pose, 30..500 (default: 60)")
    parser.add_argument("--timeout", type=_seconds(0.1, 120), default=10.0,
                        help="capture deadline in seconds after settling (default: 10)")
    parser.add_argument("--settle-s", type=_seconds(0, 30), default=2.0,
                        help="settling delay after Enter, 0..30 seconds (default: 2)")
    return parser


def _atomic_save(path: Path, document: dict, expected: tuple[int, int] | None):
    """Create without clobbering, then atomically replace only our own file."""
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            os.fchmod(stream.fileno(), 0o600)
            json.dump(document, stream, allow_nan=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            info = os.fstat(stream.fileno())
            identity = (info.st_dev, info.st_ino)
        if expected is None:
            # Hard-link publication is atomic and fails even for a dangling
            # output symlink. The temporary file lives on the same filesystem.
            os.link(temporary, path)
        else:
            current = path.lstat()
            if (current.st_dev, current.st_ino) != expected:
                raise RuntimeError("output was replaced externally; refusing to overwrite it")
            os.replace(temporary, path)
        return identity
    finally:
        if os.path.lexists(temporary):
            os.unlink(temporary)


def _check_source(source, side) -> None:
    if source.fatal_error:
        raise RuntimeError(source.fatal_error)
    unexpected = source.unexpected_device_ids().get(side)
    if unexpected:
        raise RuntimeError(f"unexpected {side.value} glove IDs: {sorted(unexpected)}")


def _capture(source, side, args, last_sequence: int, last_receipt: float):
    settle_end = time.monotonic() + args.settle_s
    while time.monotonic() < settle_end:
        _check_source(source, side)
        time.sleep(min(0.01, max(0, settle_end - time.monotonic())))
    started = time.monotonic()
    deadline = started + args.timeout
    samples, sequences, receipts = [], [], []
    while time.monotonic() < deadline:
        _check_source(source, side)
        observation = source.latest().get(side)
        now = time.monotonic()
        hand = None if observation is None else observation.hand
        if observation is not None and hand is not None:
            if hand.side is not side or hand.device_id != args.device_id:
                raise RuntimeError("observation hand identity changed")
            if observation.raw_device_id != args.device_id:
                raise RuntimeError("raw glove identity does not match --device-id")
            if hand.sequence < last_sequence:
                raise RuntimeError("hand sequence went backwards; restart capture with a new output")
            if (
                observation.connected
                and 0 <= now - observation.receipt_time_s <= FRESHNESS_S
                and 0 <= now - hand.receipt_time_s <= FRESHNESS_S
                and hand.receipt_time_s > max(started, last_receipt)
                and hand.sequence > last_sequence
            ):
                samples.append(hand.points_m.tolist())
                sequences.append(hand.sequence)
                receipts.append(hand.receipt_time_s)
                last_sequence, last_receipt = hand.sequence, hand.receipt_time_s
                if len(samples) == args.frames:
                    return {
                        "points_m": [
                            [median(sample[joint][axis] for sample in samples) for axis in range(3)]
                            for joint in range(21)
                        ],
                        "samples_m": samples,
                        "sequences": sequences,
                        "receipt_times_s": receipts,
                    }, last_sequence, last_receipt
        time.sleep(0.005)
    detail = source.error or "no further fresh frames from the requested glove"
    raise RuntimeError(
        f"capture timed out: {len(samples)}/{args.frames} unique fresh frames; {detail}. "
        "This incomplete pose was not saved."
    )


def capture_poses(argv=None) -> int:
    parser = _capture_parser()
    args = parser.parse_args(argv)
    output = args.output.expanduser().absolute()
    if os.path.lexists(output):
        parser.error(f"refusing to overwrite existing output: {output}")
    if not output.parent.is_dir():
        parser.error(f"output parent directory does not exist: {output.parent}")
    source = None
    saved = False
    try:
        from .ros2.observations import RosObservationSource

        side = HandSide.parse(args.side)
        document = {
            "schema": CAPTURE_SCHEMA,
            "version": 1,
            "side": args.side,
            "device_id": args.device_id,
            "created_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "poses": {},
        }
        identity = _atomic_save(output, document, None)
        saved = True
        source = RosObservationSource(
            f"leap_ik_pose_capture_{args.side}",
            topic_prefix=args.topic_prefix,
            allow_simulated=False,
            device_ids={side: args.device_id},
        )
        source.start()
        print("Constrained IK pose capture: observation only. Use the already-running glove stream.")
        print("Hold each pose through settling and capture. Ctrl-C stops; completed poses remain saved.")
        print("Raw samples are saved; palm-normalized stability and fitting happen separately.")
        last_sequence, last_receipt = -1, -1.0
        for name, instruction in POSE_INSTRUCTIONS:
            input(f"\n{name}: {instruction}\nPress Enter when ready: ")
            print(f"Settling {args.settle_s:g}s, then collecting {args.frames} fresh frames...", flush=True)
            pose, last_sequence, last_receipt = _capture(
                source, side, args, last_sequence, last_receipt
            )
            document["poses"][name] = pose
            identity = _atomic_save(output, document, identity)
            span = pose["receipt_times_s"][-1] - pose["receipt_times_s"][0]
            print(f"Saved {name}: {len(pose['sequences'])} frames over {span:.2f}s.", flush=True)
        print(f"Saved all {len(POSES)} poses to {output}; ready for normalized validation and fitting.")
        if args.profile_output is not None:
            profile = args.profile_output.expanduser().absolute()
            try:
                # Check after capture so profile errors cannot discard human
                # samples. Also prevents the profile from replacing capture.
                if os.path.lexists(profile):
                    raise FileExistsError(f"refusing to overwrite existing profile output: {profile}")
                fit_file(output, profile)
            except Exception as exc:
                print(f"Profile fitting failed: {exc}. Complete capture remains in {output}.",
                      file=sys.stderr)
                return 1
            print(f"Saved calibration profile to {profile}.")
        return 0
    except (KeyboardInterrupt, EOFError):
        print("\nCapture cancelled." + (f" Completed poses remain in {output}." if saved else ""),
              file=sys.stderr)
        return 130
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        print(f"Capture failed: {exc}" + (f" Saved poses remain in {output}." if saved else ""),
              file=sys.stderr)
        return 1
    finally:
        if source is not None:
            source.close()


def _existing_profile(path, side, device_id=None):
    """Validate saved calibration without fitting or creating ROS resources."""
    try:
        return load_profile(path, side, device_id)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        raise RuntimeError(
            f"cannot reuse {path}: {exc}; use --replace to capture a replacement"
        ) from exc


def _stop(children):
    # Every child has its own session. Never signal an existing/reused owner.
    for child in reversed(children):
        for sig, timeout in ((signal.SIGINT, 4), (signal.SIGTERM, 2), (signal.SIGKILL, 1)):
            try:
                os.killpg(child.pid, sig)
            except ProcessLookupError:
                break
            try:
                child.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                continue
            # Launch may have exited before its descendants; check the group.
            try:
                os.killpg(child.pid, 0)
            except ProcessLookupError:
                break


def _wait(source, predicate, children, seconds=15):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if source.fatal_error:
            raise RuntimeError(source.fatal_error)
        if any(child.poll() is not None for child in children):
            raise RuntimeError("an owned glove-pipeline child exited; check its terminal output")
        if predicate():
            return
        time.sleep(0.05)
    raise RuntimeError("timed out waiting for the glove pipeline; SDK must already be running")


def _device(source, side, requested, children, timeout):
    seen = set()
    sequences = set()
    started = time.monotonic()

    def ready():
        obs = source.latest().get(side)
        now = time.monotonic()
        if obs is None or not obs.connected or obs.hand is None:
            return False
        hand = obs.hand
        if not (0 <= now - hand.receipt_time_s <= 0.15
                and 0 <= now - obs.receipt_time_s <= 0.15):
            return False
        if hand.device_id is None or hand.device_id != obs.raw_device_id:
            raise RuntimeError("live hand and raw glove identities do not agree")
        seen.add(hand.device_id)
        sequences.add(hand.sequence)
        if len(seen) != 1 or (requested is not None and hand.device_id != requested):
            raise RuntimeError(f"ambiguous or unexpected {side.value} glove IDs: {sorted(seen)}")
        return now - started >= 1 and len(sequences) >= 3

    _wait(source, ready, children, timeout)
    return next(iter(seen))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Valid profiles matching the discovered glove are skipped by default. "
               "Outputs: .local/calibration/{side}-captures.json and {side}.json. "
               "The external SDK must already be running.",
    )
    parser.add_argument("--side", required=True, choices=("left", "right"))
    parser.add_argument("--device-id", type=_integer(0, 0xFFFFFFFF))
    parser.add_argument("--topic-prefix", type=_topic_prefix, default="rokoko")
    parser.add_argument("--frames", type=_integer(30, 500), default=60)
    parser.add_argument("--timeout", type=_seconds(0.1, 120), default=10.0)
    parser.add_argument("--settle-s", type=_seconds(0, 30), default=2.0)
    parser.add_argument("--replace", action="store_true",
                        help="recapture even valid profiles; retain existing files as timestamped backups")
    args = parser.parse_args(argv)
    directory = Path(__file__).resolve().parents[2] / ".local/calibration"
    capture_path = directory / f"{args.side}-captures.json"
    profile_path = directory / f"{args.side}.json"
    for path in (capture_path, profile_path):
        if path.is_dir():
            parser.error(f"output is a directory: {path}")
    children = []
    source = None
    try:
        # Fail before starting children for an incomplete/invalid existing
        # capture. A valid profile is only skipped after checking the live ID.
        if not args.replace:
            if os.path.lexists(profile_path):
                _existing_profile(profile_path, args.side)
            elif os.path.lexists(capture_path):
                raise RuntimeError(
                    f"capture exists without a valid profile: {capture_path}; "
                    "fit the saved capture separately or use --replace"
                )
        from .ros2.observations import RosObservationSource, topic_name

        # Keep this context owner alive through capture. The nested collector
        # sees rclpy.ok() and closes its subscriptions without global shutdown.
        source = RosObservationSource("leap_calibration_discovery", topic_prefix=args.topic_prefix,
                                      allow_simulated=False)
        source.start()
        # Allow DDS discovery before deciding whether an owner is absent.
        time.sleep(2)
        topics = [topic_name(args.topic_prefix, side) for side in HandSide]
        counts = [source.node.count_publishers(topic) for topic in topics]
        if any(count > 1 for count in counts):
            raise RuntimeError("multiple observation publishers; refusing to add another owner")

        def start(command):
            children.append(subprocess.Popen(
                command, start_new_session=True, stdin=subprocess.DEVNULL,
            ))

        if not any(counts):
            official = "/rkk_hand_bridge/hand/joints"
            bridge_count = source.node.count_publishers(official)
            if bridge_count > 1:
                raise RuntimeError("multiple official bridge publishers")
            if bridge_count == 0:
                # A solver without a discoverable bridge must not be duplicated.
                with socket.socket() as probe:
                    probe.settimeout(0.3)
                    if probe.connect_ex(("127.0.0.1", 12277)) == 0:
                        raise RuntimeError("solver port is already owned but no bridge is discoverable; refusing duplicate startup")
                start(["ros2", "launch", "leap_teleop", "rokoko.launch.py"])
                _wait(source, lambda: source.node.count_publishers(official) == 1, children)
            start([sys.executable, "-m", "leap_retargeting.ros2", "rokoko",
                   "--topic-prefix", args.topic_prefix])
        else:
            print("Reusing existing observation publisher(s); existing processes will be left running.")
        directory.mkdir(parents=True, exist_ok=True)
        side = HandSide.parse(args.side)
        topic = topic_name(args.topic_prefix, side)
        _wait(source, lambda: source.node.count_publishers(topic) == 1, children)
        device = _device(source, side, args.device_id, children, args.timeout)
        if not args.replace and os.path.lexists(profile_path):
            _existing_profile(profile_path, args.side, device)
            print(f"Skipping {args.side}: valid profile {profile_path} matches live device {device}.",
                  flush=True)
            return 0
        if not args.replace and os.path.lexists(capture_path):
            raise RuntimeError(f"capture already exists: {capture_path}; use --replace explicitly")
        print(f"Capturing {args.side}: live side/raw identity agrees on device {device}.")
        if args.replace:
            for path in (capture_path, profile_path):
                # Preserve the previous data until the new capture succeeds.
                if os.path.lexists(path):
                    backup = path.with_name(f"{path.name}.{time.time_ns()}.bak")
                    os.rename(path, backup)
                    print(f"Previous output retained at {backup}")
        return capture_poses([
            "--side", args.side, "--device-id", str(device),
            "--output", str(capture_path), "--profile-output", str(profile_path),
            "--topic-prefix", args.topic_prefix, "--frames", str(args.frames),
            "--timeout", str(args.timeout), "--settle-s", str(args.settle_s),
        ])
    except KeyboardInterrupt:
        return 130
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        print(f"Calibration failed: {exc}", file=sys.stderr)
        return 1
    finally:
        try:
            _stop(children)
        finally:
            if source is not None:
                source.close()


def module_main(argv=None):
    """Expose offline fitting and direct capture only through the module CLI."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0] == "fit":
        return fit_main(arguments[1:])
    if arguments and arguments[0] == "capture":
        return capture_poses(arguments[1:])
    return main(arguments)


if __name__ == "__main__":
    raise SystemExit(module_main())
