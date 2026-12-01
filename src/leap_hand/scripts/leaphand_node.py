#!/usr/bin/env python3
# Copied from LEAP_Hand_API; local changes are recorded in ../PROVENANCE.json.

import json
import time
import uuid

import leap_hand_utils.leap_hand_utils as lhu
import numpy as np
import rclpy
from leap_hand_utils.dynamixel_client import DynamixelClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, String
from std_srvs.srv import SetBool

from leap_hand.srv import LeapEffort, LeapPosition, LeapPosVelEff, LeapVelocity

# LEAP hand conventions:
# 180 is flat out home pose for the index, middle, ring, finger MCPs.
# Applying a positive angle closes the joints more and more to curl closed.
# The MCP is centered at 180 and can move positive or negative to that.

# The joint numbering goes from Index (0-3), Middle(4-7), Ring(8-11) to Thumb(12-15) and from MCP Side, MCP Forward, PIP, DIP for each finger.
# For instance, the MCP Side of Index is ID 0, the MCP Forward of Ring is 9, the DIP of Ring is 11

# Feedback is requested through services. Use a combined read when several
# measurements are needed to avoid unnecessary serial traffic.


class LeapNode(Node):
    def __init__(self):
        super().__init__("leaphand_node")
        # Some parameters to control the hand
        self.kP = self.declare_parameter("kP", 600.0).get_parameter_value().double_value
        self.kI = self.declare_parameter("kI", 0.0).get_parameter_value().double_value
        self.kD = self.declare_parameter("kD", 200.0).get_parameter_value().double_value
        self.curr_lim = (
            self.declare_parameter("curr_lim", 350.0).get_parameter_value().double_value
        )
        port = self.declare_parameter("port", "").value
        self.command_timeout = self.declare_parameter("command_timeout", 0.25).value
        self.max_velocity = self.declare_parameter("max_velocity", 1.5).value
        self.home_velocity = self.declare_parameter("home_velocity", 0.5).value
        self.home_tolerance = self.declare_parameter("home_tolerance", 0.05).value
        self.home_timeout = self.declare_parameter("home_timeout", 15.0).value
        self.control_hz = self.declare_parameter("control_hz", 30.0).value
        self.operator_control = self.declare_parameter("operator_control", True).value
        self.control_timeout = self.declare_parameter("control_timeout", 0.25).value
        self.control_token = None
        self.control_received_time = 0.0
        self.control_sequence = -1
        self.revoked_tokens = set()
        if not port:
            raise ValueError("Set the port parameter to the exact LEAP serial device")
        if not 0 < self.command_timeout <= 0.25 or not 0 < self.max_velocity <= 4.8:
            raise ValueError(
                "Require 0 < command_timeout <= 0.25 and 0 < max_velocity <= 4.8"
            )
        if not all(
            np.isfinite(v) and v >= 0
            for v in (self.kP, self.kI, self.kD, self.curr_lim)
        ):
            raise ValueError("Gains and current limit must be finite and nonnegative")
        if not 0 < self.home_velocity <= self.max_velocity:
            raise ValueError("Require 0 < home_velocity <= max_velocity")
        if not np.isfinite(self.control_hz) or not 1 <= self.control_hz <= 500:
            raise ValueError("control_hz must be in [1, 500]")
        if not np.isfinite(self.control_timeout) or not 0 < self.control_timeout <= 0.25:
            raise ValueError("control_timeout must be in (0, 0.25]")
        if (
            not 0 < self.home_tolerance <= 0.1
            or not np.isfinite(self.home_timeout)
            or self.home_timeout <= 0
        ):
            raise ValueError(
                "Require 0 < home_tolerance <= 0.1 and finite home_timeout > 0"
            )
        self.enabled = False
        self.state = "disabled"
        self.last_command_time = None
        self.last_command_stamp_ns = None
        self.last_write_time = time.monotonic()
        # Model zero is pi radians in the upstream servo convention.
        self.home_pos = np.full(16, np.pi)
        self.target_pos = self.home_pos.copy()
        self.curr_pos = self.home_pos.copy()
        self.enabled_pub = self.create_publisher(
            Bool,
            "enabled",
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
        )
        self.state_pub = self.create_publisher(
            String,
            "state",
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
        )
        self.create_service(SetBool, "set_enabled", self._set_enabled)
        # ROS graph queries do not apply topic remappings. Use the same final
        # topic for subscription and publisher-identity checks.
        self.permit_topic = self.resolve_topic_name("/leap/physical/permit")
        if self.operator_control:
            self.create_subscription(
                String, self.permit_topic, self._receive_permit, 1
            )

        # Subscribes to a variety of sources that can command the hand
        self.create_subscription(JointState, "cmd_leap", self._receive_pose, 1)
        if not self.operator_control:
            self.create_subscription(JointState, "cmd_allegro", self._receive_allegro, 1)
            self.create_subscription(JointState, "cmd_ones", self._receive_ones, 1)

        # Creates services that can give information about the hand out
        self.create_service(LeapPosition, "leap_position", self.pos_srv)
        self.create_service(LeapVelocity, "leap_velocity", self.vel_srv)
        self.create_service(LeapEffort, "leap_effort", self.eff_srv)
        self.create_service(LeapPosVelEff, "leap_pos_vel_eff", self.pos_vel_eff_srv)
        self.create_service(LeapPosVelEff, "leap_pos_vel", self.pos_vel_srv)
        # One explicitly selected serial device per driver instance.
        self.motors = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
        self.dxl_client = DynamixelClient(self.motors, port, 4000000)
        try:
            self.dxl_client.connect()
            self._configure_motors()
            if self.operator_control:
                # No goal-position or torque-on write before a fresh operator permit.
                self._publish_status()
                self.get_logger().info("Torque OFF; waiting for operator control")
            else:
                self._begin_motion()
            self.create_timer(1.0 / self.control_hz, self._control_tick)
        except Exception:
            # __init__ failures do not reach main's normal node cleanup.
            try:
                self.dxl_client.disconnect()
            finally:
                super().destroy_node()
            raise

    def _configure_motors(self):
        # Use BiDex example gains and the upstream control mode; configure torque-off.
        self.dxl_client.set_torque_enabled(self.motors, False, retries=0)
        self.dxl_client.sync_write(self.motors, np.ones(16) * 5, 11, 1)
        self.dxl_client.sync_write(self.motors, np.ones(16) * self.kP, 84, 2)
        self.dxl_client.sync_write([0, 4, 8], np.ones(3) * (self.kP * 0.75), 84, 2)
        self.dxl_client.sync_write(self.motors, np.ones(16) * self.kI, 82, 2)
        self.dxl_client.sync_write(self.motors, np.ones(16) * self.kD, 80, 2)
        self.dxl_client.sync_write([0, 4, 8], np.ones(3) * (self.kD * 0.75), 80, 2)
        self.dxl_client.sync_write(self.motors, np.ones(16) * self.curr_lim, 102, 2)

    @staticmethod
    def _validate_pose(positions):
        pose = np.asarray(positions, dtype=float)
        if pose.shape != (16,) or not np.all(np.isfinite(pose)):
            raise ValueError(
                "Expected 16 finite LEAP servo-space radians in motor-ID order"
            )
        if np.any(pose < 0) or np.any(pose > 2 * np.pi):
            raise ValueError(
                "LEAP servo radians must be in [0, 2*pi], including the pi offset"
            )
        return pose.copy()

    def _commands_fresh(self):
        return (
            self.last_command_time is not None
            and time.monotonic() - self.last_command_time <= self.command_timeout
        )

    def _begin_motion(self, tracking=False):
        self.curr_pos = self._validate_pose(self.dxl_client.read_pos())
        self.dxl_client.write_desired_pos(self.motors, self.curr_pos)
        if tracking and not self._commands_fresh():
            raise ValueError("Joint command expired while seeding measured pose")
        if self.operator_control and not self._permit_fresh():
            raise ValueError("Operator permit expired while seeding measured pose")
        self.dxl_client.set_torque_enabled(self.motors, True, retries=0)
        if tracking and not self._commands_fresh():
            raise ValueError("Joint command expired during torque activation")
        if self.operator_control and not self._permit_fresh():
            raise ValueError("Operator permit expired during torque activation")
        self.enabled = True
        self.last_write_time = time.monotonic()
        if tracking:
            self.state = "tracking"
        else:
            self.state = "homing"
            self.target_pos = self.home_pos.copy()
            self.last_command_time = None
            self.home_started_time = self.last_write_time
        self._publish_status()
        self.get_logger().info(
            f"LEAP {self.state}; model-zero home is servo pi radians"
        )

    def _publish_status(self):
        if not self.context.ok():
            return
        try:
            self.enabled_pub.publish(Bool(data=self.enabled))
            self.state_pub.publish(String(data=self.state))
        except RuntimeError:
            # SIGINT can invalidate ROS between the check and publication.
            # Serial torque-off/cleanup must still complete in that case.
            if self.context.ok():
                raise

    def _permit_fresh(self):
        return (
            self.control_token is not None
            and time.monotonic() - self.control_received_time <= self.control_timeout
        )

    def _receive_permit(self, message):
        try:
            if self.count_publishers(self.permit_topic) != 1:
                raise ValueError("Require exactly one operator controller")
            permit = json.loads(message.data)
            if not isinstance(permit, dict) or type(permit.get("enabled")) is not bool:
                raise ValueError("Invalid operator permit")
            if not permit["enabled"]:
                if self.enabled or self.control_token is not None:
                    self._disable()
                return
            token = str(uuid.UUID(permit["token"]))
            if token in self.revoked_tokens:
                return  # A faulted/stopped session can never automatically re-enable.
            stamp, sequence = permit["stamp_ns"], permit["sequence"]
            if type(stamp) is not int or type(sequence) is not int or sequence < 0:
                raise ValueError("Invalid operator permit timestamp/sequence")
            age = (self.get_clock().now().nanoseconds - stamp) / 1e9
            if not -0.02 <= age <= self.control_timeout:
                raise ValueError("Stale or future-dated operator permit")
            if self.control_token is not None and token != self.control_token:
                raise ValueError("Operator controller changed while enabled")
            if self.control_token == token and sequence <= self.control_sequence:
                return
            self.control_token = token
            self.control_sequence = sequence
            self.control_received_time = time.monotonic() - max(0.0, age)
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            self.get_logger().error(str(exc))
            # A disabled driver already verified torque-off at startup/stop.
            # Rejected heartbeats must not generate serial traffic at 60 Hz.
            # Active, pending-start and uncertain/fault states still stop.
            if self.enabled or self.control_token is not None or self.state != "disabled":
                self._disable()

    # Receive LEAP pose and directly control the robot.  Fully open here is 180 and increases in this value closes the hand.
    def _receive_pose(self, msg):
        try:
            pose = self._validate_pose(msg.position)
            stamp = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
            if self.operator_control:
                from leap_retargeting.contracts import LEAP_V1_ROS_JOINT_NAMES

                if (
                    self.count_publishers("cmd_leap") != 1
                    or msg.header.frame_id != "leap_v1_servo"
                    or list(msg.name) != list(LEAP_V1_ROS_JOINT_NAMES)
                    or stamp <= 0
                ):
                    raise ValueError("Operator control requires one stamped LEAP retargeter in motor order")
            age = (self.get_clock().now().nanoseconds - stamp) / 1e9 if stamp else 0.0
            if not -0.02 <= age <= self.command_timeout:
                raise ValueError("Stale or future-dated joint command")
            if self.state == "homing":
                return  # A new command after home is required for the handoff.
            if (stamp and self.last_command_stamp_ns is not None
                    and stamp <= self.last_command_stamp_ns):
                return  # A delayed command cannot replace a newer accepted goal.
            self.target_pos = pose
            self.last_command_time = time.monotonic() - max(0.0, age)
            self.last_command_stamp_ns = stamp
            if self.state == "holding":
                self.state = "tracking"
                self.get_logger().info("Following absolute LEAP joint targets")
        except (ValueError, OSError) as exc:
            self.get_logger().error(str(exc))
            self._disable()

    # Allegro compatibility, first read the allegro publisher and then convert to leap
    # It adds 180 to the input to make the fully open position at 0 instead of 180.
    def _receive_allegro(self, msg):
        try:
            msg.position = lhu.allegro_to_LEAPhand(msg.position, zeros=False).tolist()
        except (ValueError, TypeError) as exc:
            self.get_logger().error(str(exc))
            self._disable()
            return
        self._receive_pose(msg)

    # Sim compatibility, first read the sim publisher and then convert to leap
    # Sim compatibility for policies, it assumes the ranges are [-1,1] and then convert to leap hand ranges.
    def _receive_ones(self, msg):
        try:
            msg.position = lhu.sim_ones_to_LEAPhand(np.array(msg.position)).tolist()
        except (ValueError, TypeError) as exc:
            self.get_logger().error(str(exc))
            self._disable()
            return
        self._receive_pose(msg)

    def _disable(self):
        if self.control_token is not None:
            self.revoked_tokens.add(self.control_token)
        self.control_token = None
        self.control_sequence = -1
        self.enabled = False
        self.state = "stopping"
        self.last_command_time = None
        self.last_command_stamp_ns = None
        try:
            self.dxl_client.set_torque_enabled(self.motors, False, retries=0)
        except OSError:
            self.state = "fault"
            raise
        else:
            self.state = "disabled"
        finally:
            self._publish_status()

    def _set_enabled(self, request, response):
        try:
            if not request.data:
                self._disable()
            elif self.operator_control:
                raise ValueError("Use Enter in the controller terminal to enable the selected hands")
            elif not self.enabled:
                self._begin_motion(tracking=self._commands_fresh())
            self._publish_status()
            response.success = True
            response.message = self.state
        except (ValueError, OSError) as exc:
            response.success = False
            response.message = str(exc)
            try:
                self._disable()
            except OSError as disable_error:
                response.message += f"; torque-off failed: {disable_error}"
        return response

    def _control_tick(self):
        try:
            now = time.monotonic()
            if self.operator_control:
                if self.control_token is not None and not self._permit_fresh():
                    raise ValueError("Operator controller heartbeat expired")
                if self.control_token is not None and not self.enabled:
                    if not self._commands_fresh():
                        raise ValueError("Fresh glove targets required when enabling control")
                    self._begin_motion(tracking=True)
                    now = time.monotonic()
            if self.state == "tracking" and not self._commands_fresh():
                raise ValueError("Joint commands expired; disabling torque")
            if (
                self.state == "homing"
                and now - self.home_started_time > self.home_timeout
            ):
                raise ValueError(
                    "Home position not reached before home_timeout; disabling torque"
                )
            if self.enabled:
                velocity = (
                    self.home_velocity if self.state == "homing" else self.max_velocity
                )
                step = min(0.08, velocity * max(0.0, now - self.last_write_time))
                command = self.curr_pos + np.clip(
                    self.target_pos - self.curr_pos, -step, step
                )
                self.dxl_client.write_desired_pos(self.motors, command)
                self.curr_pos = command
                self.last_write_time = now
                if self.state == "homing" and np.allclose(
                    command, self.home_pos, atol=1e-6, rtol=0
                ):
                    measured = self._validate_pose(self.dxl_client.read_pos())
                    if np.max(np.abs(measured - self.home_pos)) <= self.home_tolerance:
                        self.state = "holding"
                        self.get_logger().info(
                            "Holding model-zero home; ready for open-hand calibration"
                        )
        except (ValueError, OSError) as exc:
            self.get_logger().error(str(exc))
            self._disable()
        self._publish_status()

    def destroy_node(self):
        try:
            self.dxl_client.disconnect()
        finally:
            super().destroy_node()

    # Service that reads and returns the pos of the robot in regular LEAP Embodiment scaling.
    def pos_srv(self, request, response):
        response.position = self.dxl_client.read_pos().tolist()
        return response

    # Service that reads and returns the vel of the robot in LEAP Embodiment
    def vel_srv(self, request, response):
        response.velocity = self.dxl_client.read_vel().tolist()
        return response

    # Service that reads and returns the effort/current of the robot in LEAP Embodiment
    def eff_srv(self, request, response):
        response.effort = self.dxl_client.read_cur().tolist()
        return response

    # Use these combined services to save a lot of latency if you need multiple datapoints
    def pos_vel_srv(self, request, response):
        output = self.dxl_client.read_pos_vel()
        response.position = output[0].tolist()
        response.velocity = output[1].tolist()
        response.effort = np.zeros_like(output[1]).tolist()
        return response

    # Use these combined services to save a lot of latency if you need multiple datapoints
    def pos_vel_eff_srv(self, request, response):
        output = self.dxl_client.read_pos_vel_cur()
        response.position = output[0].tolist()
        response.velocity = output[1].tolist()
        response.effort = output[2].tolist()
        return response


def main(args=None):
    rclpy.init(args=args)
    leaphand_node = None
    try:
        leaphand_node = LeapNode()
        rclpy.spin(leaphand_node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        if leaphand_node is not None:
            leaphand_node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
