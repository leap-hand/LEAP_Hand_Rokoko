from __future__ import annotations

import argparse
import threading
import time
from pathlib import Path

import numpy as np
import rclpy
import yaml
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from std_srvs.srv import Trigger

from ..contracts import (
    LEAP_V1_ROS_JOINT_NAMES,
    OpenReferenceWindow,
)
from ..retarget import LeapV1Retargeter
from ..rokoko.smartglove import HandSide
from ..session import RetargetSession
from .observations import RosObservationSource


class LeapCommandPublisher:
    """Reuse the retargeter/session; hardware owns its own serial connection."""

    def __init__(self, args: argparse.Namespace) -> None:
        profile_path = getattr(args, "pose_calibration", None)
        if profile_path is not None:
            from ..calibration import load_profile
            profile = load_profile(profile_path, args.side, args.glove_id)
            args.glove_id = profile["device_id"]
        self.side = HandSide.parse(args.side)
        self.preview = args.preview
        self.auto_calibrate = args.auto_calibrate
        self.calibrated = False
        self.driver_state: str | None = None
        self.driver_status_time = 0.0
        self.last_detail = ""
        self.output_state = "waiting"
        self._startup_wait_state = None
        retargeter = LeapV1Retargeter(
            side=self.side,
            retarget_config_path=args.retarget_config,
            physical_output=not args.preview,
            pose_calibration_path=profile_path,
        )
        if profile_path is not None:
            retargeter.use_saved_reference()
            self.calibrated = True
        # The driver owns homing, torque, and the measured-pose command ramp.
        self.session = RetargetSession(
            retargeter,
            require_ready=False,
            ramp_duration_s=0.0,
        )
        self._reference_window = OpenReferenceWindow(self.session.stale_timeout_s)
        self.source = RosObservationSource(
            "leap_retargeter",
            topic_prefix=args.topic_prefix,
            allow_simulated=args.preview,
            device_ids={} if args.glove_id is None else {self.side: args.glove_id},
        )
        # Keep solving and command services off the observation reader's
        # single-threaded executor so a slow solve cannot delay fresh inputs.
        self.node = Node(
            f"{self.source.node.get_name()}_control",
            namespace=self.source.node.get_namespace(),
            use_global_arguments=False,
        )
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self.node)
        self._thread: threading.Thread | None = None
        self._control_error: Exception | None = None
        self._closed = False
        prefix = f"/{'leap_preview' if args.preview else 'leap'}/{self.side.value}"
        self.commands = self.node.create_publisher(JointState, f"{prefix}/cmd_leap", 1)
        self.targets = self.node.create_publisher(
            JointState, f"{prefix}/joint_targets", 1
        )
        self.node.create_service(Trigger, f"{prefix}/calibrate", self._calibrate)
        self.node.create_subscription(
            String,
            f"{prefix}/state",
            self._driver_status,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
        )
        self.node.create_timer(1.0 / args.rate_hz, self._tick)
        self.node.get_logger().info(
            f"Constrained IK at {args.rate_hz:g} Hz: {prefix}/cmd_leap; "
            + ("saved calibration loaded; waiting for fresh glove frames" if self.calibrated else
               "hold your hand open for automatic reference capture"
               if self.auto_calibrate else f"open your hand and call {prefix}/calibrate")
        )

    def _driver_status(self, message: String) -> None:
        self.driver_state = message.data
        self.driver_status_time = time.monotonic()

    def _frame(self):
        unexpected = self.source.unexpected_device_ids()
        if unexpected.get(self.side):
            raise RuntimeError(
                f"Glove identity changed: {unexpected[self.side]}; restart retargeter"
            )
        frame = self.source.hand_frames(time.monotonic()).get(self.side)
        if frame is None:
            raise RuntimeError(
                self.source.error or f"No fresh {self.side.value} glove frame"
            )
        return frame

    def _update_reference_window(self):
        try:
            frame = self._frame()
            return self._reference_window.update(frame, now_s=time.monotonic())
        except (ValueError, RuntimeError):
            self._reference_window.reset()
            raise

    def _capture_reference(self):
        if not self.preview and (
            self.driver_state not in ("holding", "disabled")
            or time.monotonic() - self.driver_status_time > 0.25
        ):
            raise RuntimeError("Waiting for the LEAP driver to be disabled or holding")
        reference = self._update_reference_window()
        if reference is None:
            raise RuntimeError(
                "Hold your hand open and still for 0.4 s "
                "(palm-relative landmark motion must stay within 3 mm RMS)"
            )
        frame, metrics = reference
        self.calibrated = False
        self.session.reset()
        self.session.retargeter.calibrate(frame.points_m)
        self.session.submit(frame)
        self.calibrated = True
        self.last_detail = ""
        self.node.get_logger().info(
            f"{self.side.value}: open reference accepted: device_id={frame.device_id} "
            f"source_sequence={frame.sequence} receipt_time_s={frame.receipt_time_s:.9f} "
            f"thumb_extension_ratio={metrics['thumb_extension_ratio']:.6f}"
        )

    def _calibrate(self, request, response):
        del request
        try:
            self._capture_reference()
            response.success = True
            response.message = (
                "Open reference accepted; publishing absolute joint targets. "
                "A disabled driver still requires its configured enable control."
            )
        except (ValueError, RuntimeError) as exc:
            response.success = False
            response.message = str(exc)
        return response

    def _report_startup_wait(self, error):
        """Explain a blocked startup once per state, without numeric pose spam."""
        detail = str(error)
        if "multiple publishers" in detail:
            state = "duplicate_input"
            message = "Multiple glove input publishers. Stop duplicate rokoko_input processes."
        elif "publisher restarted" in detail or "identity" in detail.lower() or "glove ID" in detail:
            state, message = "identity", detail
        elif "No fresh" in detail or "stale" in detail.lower():
            state = "input"
            message = "Waiting for fresh glove input; check the SDK, bridge and single input adapter."
        elif "saved calibration" in detail:
            state = "profile"
            message = "Open pose differs from the saved calibration; repeat the captured open pose or recapture."
        elif "open-hand" in detail or "Hold your hand open" in detail:
            state = "pose"
            message = "Waiting for a steady open hand with the thumb straight and spread."
        else:
            state, message = "other", detail
        if state != self._startup_wait_state:
            self.node.get_logger().info(f"{self.side.value}: {message}")
            self._startup_wait_state = state

    def _suspend(self, detail: str) -> None:
        if self.output_state != "unavailable":
            self.node.get_logger().warning(f"{detail}; no fresh command; reference preserved")
        self.output_state = "unavailable"
        self.last_detail = detail

    def _tick(self) -> None:
        if self._closed:
            return
        if (self.calibrated or not self.auto_calibrate) and self.session.retargeter.pose_calibration is None:
            # Keep a ready window available for the nonblocking manual service;
            # a closed/moving hand only resets acquisition, never solver state.
            try:
                self._update_reference_window()
            except (ValueError, RuntimeError):
                pass
        if not self.calibrated:
            if not self.auto_calibrate:
                return
            try:
                self._capture_reference()
            except (ValueError, RuntimeError) as exc:
                # The startup instruction already asks for an open, steady
                # hand. Expected pose rejections are not runtime faults and
                # must not flood the operator's terminal with numeric gates.
                # Keep the gate and explain transport/profile failures. Pose
                # details remain available through the calibration service.
                self._report_startup_wait(exc)
                return
        try:
            frame = self._frame()
            self.session.submit(frame)
            output = self.session.tick(now_s=time.monotonic(), ready=True)
            if self._closed:
                return
            # A slow solve must not turn an expired input into a fresh command.
            age = time.monotonic() - frame.receipt_time_s
            if not 0 <= age <= self.session.stale_timeout_s:
                raise RuntimeError("Input expired during solve")
            stamp_ns = self.node.get_clock().now().nanoseconds - int(age * 1e9)
            if output.command is None:
                self._suspend(output.detail)
                return
            model = output.command.positions_rad
            for publisher, positions, space in (
                (self.targets, model, "leap_v1_model"),
                (self.commands, model + np.pi, "leap_v1_servo"),
            ):
                message = JointState()
                message.header.stamp.sec, message.header.stamp.nanosec = divmod(
                    stamp_ns, 1_000_000_000
                )
                message.header.frame_id = space
                message.name = list(LEAP_V1_ROS_JOINT_NAMES)
                message.position = positions.tolist()
                publisher.publish(message)
            if self.output_state == "unavailable":
                self.node.get_logger().info(
                    f"{self.side.value}: accepted fresh target; tracking resumed "
                    "with the existing reference"
                )
            self.output_state = "tracking"
            self.last_detail = ""
        except (ValueError, RuntimeError) as exc:
            self._suspend(str(exc))

    def start(self) -> None:
        if self._closed or self._thread is not None:
            raise RuntimeError("retargeter control executor is single-use")
        self.source.start()
        self._thread = threading.Thread(
            target=self._spin_control,
            daemon=True,
            name="leap-retargeter-control",
        )
        self._thread.start()

    def _spin_control(self) -> None:
        try:
            self._executor.spin()
        except Exception as exc:
            if not self._closed:
                self._control_error = exc

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        # Wait for the current solve to unwind before destroying its ROS node.
        self._executor.shutdown()
        if self._thread is not None:
            self._thread.join()
        self.source.close()
        self.session.retargeter.close()
        self.node.destroy_node()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", choices=("left", "right"), required=True)
    parser.add_argument(
        "--glove-id", type=int, help="exact Rokoko glove ID; required outside preview"
    )
    parser.add_argument("--topic-prefix", default="rokoko")
    parser.add_argument("--retarget-config", type=Path)
    parser.add_argument("--rate-hz", type=float, help="override retargeting.rate_hz in the hand YAML")
    parser.add_argument("--auto-calibrate", action="store_true")
    parser.add_argument("--pose-calibration", type=Path,
                        help="private measured-pose calibration profile, bound to glove ID and side")
    parser.add_argument(
        "--preview",
        action="store_true",
        help="publish simulation targets only under /leap_preview",
    )
    parser.add_argument("--duration-s", type=float, default=0.0)
    args = parser.parse_args(argv)
    settings = {}
    if args.retarget_config is not None:
        payload = yaml.safe_load(args.retarget_config.read_text())
        if not isinstance(payload, dict):
            parser.error("retargeting config must be a mapping")
        settings = payload.get("retargeting", {})
        if not isinstance(settings, dict) or set(settings) - {"rate_hz"}:
            parser.error("retargeting settings support rate_hz")
    if args.rate_hz is None:
        args.rate_hz = settings.get("rate_hz", 30.0)
    if (
        isinstance(args.rate_hz, bool)
        or not isinstance(args.rate_hz, (float, int))
        or not np.isfinite(args.rate_hz)
        or not 1 <= args.rate_hz <= 500
    ):
        parser.error("rate_hz must be a finite number in [1, 500]")
    if not args.preview and args.glove_id is None:
        parser.error("--glove-id is required for physical-hand command publication")
    if args.glove_id is not None and not 0 <= args.glove_id <= 0xFFFFFFFF:
        parser.error("--glove-id must be in 0..4294967295")
    if not args.topic_prefix.strip("/"):
        parser.error("--topic-prefix must be non-empty")
    if not np.isfinite(args.duration_s) or args.duration_s < 0:
        parser.error("--duration-s must be finite and nonnegative")
    runner = LeapCommandPublisher(args)
    try:
        runner.start()
        started = time.monotonic()
        while rclpy.ok() and (
            not args.duration_s or time.monotonic() - started < args.duration_s
        ):
            if runner.source.fatal_error:
                raise RuntimeError(runner.source.fatal_error)
            if runner._control_error is not None:
                raise RuntimeError(f"retargeter control failed: {runner._control_error}")
            time.sleep(0.02)
    finally:
        runner.close()
    return 0
