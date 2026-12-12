# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Calibration module for the web interface.

This module provides calibration functionality similar to the CLI calibrate.py,
but adapted for the web interface with step-by-step guidance.
"""

import logging
import os
import threading
import time
import traceback
from contextlib import suppress
from dataclasses import dataclass
from typing import Any, Literal

from lerobot.motors import MotorCalibration
from lerobot.motors.feetech import OperatingMode
from lerobot.robots import (
    Robot,
    make_robot_from_config,
)
from lerobot.teleoperators import (
    Teleoperator,
    make_teleoperator_from_config,
)
from lerobot.utils.utils import init_logging

from .utils.devices import hold_device, release_held_devices, safe_disconnect_device

logger = logging.getLogger(__name__)

# Feetech sts3215 Present_Position readings are 12-bit (0-4095). A reading at or
# below 0, or at/above this loose ceiling, is a bad frame (disconnected motor or
# an encoder wrap-around) rather than a real joint position, so it's filtered out
# everywhere a raw position is consumed.
_MIN_VALID_POSITION = 0
_MAX_VALID_POSITION = 5000

# A single-frame jump larger than this is the encoder wrapping past 0/4095
# (a ~4096-step delta), not real motion — see CalibrationDiscontinuityError.
_MAX_POSITION_JUMP = 2000

# A recorded min..max sweep smaller than this many encoder steps means the joint
# barely moved; the user is warned their range of motion looks insufficient.
_MIN_CALIBRATION_RANGE = 100

# LeRobot's own SO-101 calibration never records the wrist roll: it turns all the
# way round, so its range is the whole encoder and nobody has to rotate it.
FULL_TURN_MOTORS = ("wrist_roll",)
_FULL_TURN_RANGE = (0, 4095)

FAILED_READS_BEFORE_RECONNECT = 5
RECONNECT_WAIT_S = 90.0
RECONNECT_POLL_S = 1.0
NO_ROBOT_MESSAGE = "Open Calibration from a robot on the home page, so the result is saved to that robot."
DELETED_ROBOT_MESSAGE = (
    "This robot was deleted. Go back to the home page, pick the robot again and calibrate."
)


class CalibrationNotSavedError(Exception):
    """A calibration that can't be recorded against its robot has not succeeded."""


class ArmDidNotComeBackError(Exception):
    """The arm's USB connection dropped and stayed gone for the whole reconnect window."""


def _is_valid_position(pos: float) -> bool:
    """True when a raw Present_Position reading sits within the plausible encoder
    range, filtering out 0/negative/extreme bad frames before they pollute the
    recorded min/max."""
    return _MIN_VALID_POSITION < pos < _MAX_VALID_POSITION


class CalibrationDiscontinuityError(Exception):
    """Raised when a motor position reading jumps across the encoder wrap-around.

    The Feetech encoder is 12-bit (0-4095); if calibration starts with a joint
    near a boundary, moving it past 0 or 4095 produces a single-frame delta of
    ~4096. The user-side fix is to start with all joints in the middle of their
    range, as documented in the SO-101 docs.
    """


@dataclass
class CalibrationStatus:
    """Status information for calibration process"""

    calibration_active: bool = False
    status: str = "idle"  # "idle", "connecting", "recording", "completed", "error", "stopping"
    device_type: str | None = None
    error: str | None = None
    message: str = ""
    step: int = 0  # Current calibration step
    total_steps: int = 1  # Total number of calibration steps
    current_positions: dict[str, float] = None
    recorded_ranges: dict[str, dict[str, float]] = None  # {motor: {min: val, max: val, current: val}}
    reconnecting: bool = False


@dataclass
class CalibrationRequest:
    """Request parameters for starting calibration"""

    device_type: Literal["robot", "teleop"]
    port: str
    config_file: str
    robot_name: str | None = None  # When set, write port + config back into the robot record on success


def _arm_label(device_type: str | None) -> str:
    return "follower arm" if device_type == "robot" else "leader arm"


def _role(device_type: str | None) -> str:
    return "follower" if device_type == "robot" else "leader"


def explain_calibration_error(exc: BaseException, label: str = "arm") -> str:
    """The reason calibration failed, naming the arm and the part, never the port."""
    from .hardware import describe_hardware_error, is_hardware_error, scrub_ports

    if is_hardware_error(exc):
        return describe_hardware_error(exc, label)
    return scrub_ports(str(exc).strip() or type(exc).__name__)


class CalibrationManager:
    """Manages calibration process for the web interface"""

    def __init__(self):
        self.status = CalibrationStatus()
        self.device: Robot | Teleoperator | None = None
        self.calibration_thread: threading.Thread | None = None
        self.stop_calibration = False
        self._status_lock = threading.Lock()
        self._step_complete = threading.Event()
        self._recording_active = False
        self._start_positions = {}
        self._mins = {}
        self._maxes = {}
        self._homing_offsets = {}
        self._current_request: CalibrationRequest | None = None

        # Initialize logging
        init_logging()

    def get_status(self) -> CalibrationStatus:
        """The recording loop publishes every reading; polling never touches the bus."""
        with self._status_lock:
            return self.status

    def _label(self) -> str:
        request = self._current_request
        return _arm_label(request.device_type if request else None)

    def _todays_port(self) -> str:
        request = self._current_request
        if request is None:
            return ""
        if request.robot_name:
            from .arms import current_ports

            today = current_ports(request.robot_name)
            if today is not None:
                return today[_role(request.device_type)]
        return request.port

    def _reopen(self, port: str) -> None:
        bus = self.device.bus
        handler = bus.port_handler
        with suppress(Exception):
            handler.closePort()
        handler.setPortName(port)
        bus.port = port
        bus.connect(handshake=False)
        bus.sync_read("Present_Position", normalize=False)
        with suppress(Exception):
            bus.disable_torque()

    def _reconnect(self) -> bool:
        """Wait for the arm's USB connection to come back, on whatever port Windows gives it."""
        label = self._label()
        logger.warning("The %s stopped answering; waiting for it to come back", label)
        self._update_status(
            reconnecting=True,
            message=f"The {label} disconnected. Check its USB cable; calibration carries on when it is back.",
        )
        deadline = time.time() + RECONNECT_WAIT_S
        while time.time() < deadline and not self.stop_calibration:
            port = self._todays_port()
            if port:
                try:
                    self._reopen(port)
                except Exception as exc:
                    logger.debug("Reconnect to %s failed: %s", label, exc)
                else:
                    logger.info("The %s is back; carrying on", label)
                    self._update_status(reconnecting=False, message=f"The {label} is back. Carry on.")
                    return True
            time.sleep(RECONNECT_POLL_S)
        self._update_status(reconnecting=False)
        return False

    def _retry_after_reconnect(self, step):
        try:
            return step()
        except Exception as first:
            if self.stop_calibration or not self._reconnect():
                raise first
            return step()

    def _publish_ranges(self, current: dict[str, int]) -> None:
        ranges = {
            motor: {
                "min": self._mins[motor],
                "max": self._maxes[motor],
                "current": current.get(motor, self._mins[motor]),
            }
            for motor in self._mins
        }
        with self._status_lock:
            if self.status.status == "recording":
                self.status.recorded_ranges = ranges

    def _update_status(self, **kwargs):
        """Update calibration status thread-safely"""
        with self._status_lock:
            for key, value in kwargs.items():
                if hasattr(self.status, key):
                    setattr(self.status, key, value)

    def start_calibration(self, request: CalibrationRequest) -> dict[str, Any]:
        """Start calibration process"""
        try:
            if self.status.calibration_active:
                return {"success": False, "message": "Calibration already active"}
            label = _arm_label(request.device_type)
            from .utils.config import get_robot_record, is_valid_robot_name

            if not request.robot_name or not is_valid_robot_name(request.robot_name):
                return {"success": False, "message": NO_ROBOT_MESSAGE}
            if get_robot_record(request.robot_name) is None:
                return {"success": False, "message": DELETED_ROBOT_MESSAGE}
            request.config_file = request.robot_name
            from .arms import current_ports

            today = current_ports(request.robot_name)
            if today is not None:
                request.port = today[_role(request.device_type)]
            from . import hardware

            problem = hardware.preflight_arms([(request.port, label)])
            if problem:
                return {"success": False, "message": problem}

            # Reset status and clear any previous calibration data
            self._start_positions = {}
            self._mins = {}
            self._maxes = {}
            self._homing_offsets = {}

            self._update_status(
                calibration_active=True,
                status="connecting",
                device_type=request.device_type,
                error=None,
                message=f"Starting calibration for {request.device_type}",
                step=0,
                current_positions=None,
                recorded_ranges=None,
                reconnecting=False,
            )
            self._current_request = request

            # Start calibration in a separate thread
            self.calibration_thread = threading.Thread(
                target=self._calibration_worker, args=(request,), daemon=True
            )
            self.stop_calibration = False
            self._step_complete.clear()
            self.calibration_thread.start()

            return {"success": True, "message": "Calibration started"}

        except Exception as e:
            logger.error(f"Error starting calibration: {e}")
            self._update_status(
                calibration_active=False,
                status="error",
                error=explain_calibration_error(e, _arm_label(request.device_type)),
                message="Failed to start calibration",
            )
            return {"success": False, "message": str(e)}

    def complete_step(self) -> dict[str, Any]:
        """Complete the current calibration step"""
        try:
            if not self.status.calibration_active:
                return {"success": False, "message": "No calibration active"}

            if self.status.status == "recording":
                # Complete recording step
                self._recording_active = False
                self._step_complete.set()
                return {"success": True, "message": "Range recording completed"}

            else:
                return {"success": False, "message": f"Cannot complete step in status: {self.status.status}"}

        except Exception as e:
            logger.error(f"Error completing step: {e}")
            return {"success": False, "message": str(e)}

    def stop_calibration_process(self) -> dict[str, Any]:
        """Stop calibration process"""
        try:
            if not self.status.calibration_active:
                freed = release_held_devices(logger, owner="calibration")
                return {"success": True, "message": "Nothing to stop." if not freed else "Stopped."}

            logger.info("Stopping calibration process...")
            self.stop_calibration = True
            self._recording_active = False
            self._step_complete.set()  # Unblock any waiting step

            self._update_status(status="stopping", message="Stopping calibration...")

            # Wait for thread to finish
            if self.calibration_thread and self.calibration_thread.is_alive():
                self.calibration_thread.join(timeout=5.0)

            # Ensure cleanup is called if thread didn't finish properly
            if self.calibration_thread and self.calibration_thread.is_alive():
                logger.warning("Calibration thread did not finish within timeout, forcing cleanup")

            # Force cleanup and finish
            self._cleanup_and_finish("Calibration stopped", status="idle")

            logger.info("Calibration stop completed")
            return {"success": True, "message": "Calibration stopped"}

        except Exception as e:
            logger.error(f"Error stopping calibration: {e}")
            # Force cleanup on error too
            self._cleanup_and_finish("Calibration stopped with error", status="error")
            return {"success": False, "message": str(e)}

    def _calibration_worker(self, request: CalibrationRequest):
        """Worker thread for calibration process"""
        try:
            logger.info(f"Starting calibration worker for {request.device_type}")

            # Create device configuration
            if request.device_type == "robot":
                from lerobot.robots.so_follower import SO101FollowerConfig

                config = SO101FollowerConfig(port=request.port, id=request.config_file)
            elif request.device_type == "teleop":
                from lerobot.teleoperators.so_leader import SO101LeaderConfig

                config = SO101LeaderConfig(port=request.port, id=request.config_file)
            else:
                raise ValueError(f"Unknown device type: {request.device_type}")

            self._update_status(status="connecting", message="Connecting to device...")

            # Create and connect device
            if request.device_type == "robot":
                self.device = make_robot_from_config(config)
            else:
                self.device = make_teleoperator_from_config(config)
            hold_device(self.device, "calibration")

            logger.info("Connecting to device...")
            self.device.connect(calibrate=False)

            if self.stop_calibration:
                logger.info("Calibration stopped after device connection")
                self._cleanup_and_finish("Calibration cancelled")
                return

            # Start Step 1: Homing
            self._retry_after_reconnect(self._step_homing)

            if self.stop_calibration:
                logger.info("Calibration stopped after homing step")
                self._cleanup_and_finish("Calibration cancelled")
                return

            # Start Step 2: Range Recording
            self._step_range_recording()

            if self.stop_calibration:
                logger.info("Calibration stopped after recording step")
                self._cleanup_and_finish("Calibration cancelled")
                return

            # Complete calibration
            self._complete_calibration()

            logger.info("Calibration completed and saved to the robot")
            self._cleanup_and_finish(f"Saved. The {self._label()} is calibrated.", status="completed")

        except (CalibrationDiscontinuityError, CalibrationNotSavedError, ArmDidNotComeBackError) as e:
            logger.error(f"Calibration did not finish: {e}")
            self._update_status(error=str(e))
            self._cleanup_and_finish(str(e), status="error")
        except Exception as e:
            logger.error(f"Calibration error: {e}")
            logger.error(traceback.format_exc())
            self._update_status(error=explain_calibration_error(e, _arm_label(request.device_type)))
            self._cleanup_and_finish("Calibration failed.", status="error")
        finally:
            # Ensure we always clean up and reset the active flag
            logger.info("Calibration worker thread finishing")
            if self.status.calibration_active:
                logger.warning(
                    "Worker thread ending but calibration still marked as active - forcing cleanup"
                )
                self._cleanup_and_finish("Calibration stopped", status="idle")

    def _step_homing(self):
        """Auto-capture homing offsets from the device's current position."""
        logger.info("Setting homing offsets from current position")

        # Disable torque to allow manual movement during recording
        self.device.bus.disable_torque()
        for motor in self.device.bus.motors:
            self.device.bus.write("Operating_Mode", motor, OperatingMode.POSITION.value)

        self.device.bus.reset_calibration()
        actual_positions = self.device.bus.sync_read("Present_Position", normalize=False)
        logger.info(f"Current positions for homing: {actual_positions}")

        self._homing_offsets = self.device.bus._get_half_turn_homings(actual_positions)
        logger.info(f"Calculated homing offsets: {self._homing_offsets}")

        for motor, offset in self._homing_offsets.items():
            self.device.bus.write("Homing_Offset", motor, offset)

    def _step_range_recording(self):
        """Record range of motion as the user moves all joints."""
        logger.info("Starting range recording step")

        # Initialize range tracking with retry and validation
        self._start_positions = {}
        for attempt in range(5):  # Try multiple times to get valid initial positions
            try:
                positions = self.device.bus.sync_read("Present_Position", normalize=False)
                # Validate initial positions
                valid_positions = {}
                for motor, pos in positions.items():
                    if _is_valid_position(pos):
                        valid_positions[motor] = pos

                if len(valid_positions) == len(positions):  # All positions are valid
                    self._start_positions = valid_positions
                    break
                else:
                    logger.warning(f"Attempt {attempt + 1}: Got invalid initial positions, retrying...")
                    time.sleep(0.1)
            except Exception as e:
                logger.warning(f"Attempt {attempt + 1}: Failed to read initial positions: {e}")
                time.sleep(0.1)

        if not self._start_positions:
            raise RuntimeError("Could not get valid initial positions after multiple attempts")

        logger.info(f"Starting positions for range recording: {self._start_positions}")

        self._mins = self._start_positions.copy()
        self._maxes = self._start_positions.copy()
        logger.info(f"Initialized mins: {self._mins}")
        logger.info(f"Initialized maxes: {self._maxes}")

        self._update_status(
            status="recording",
            step=1,
            message="Move each joint from one end to the other until its bar turns green. The wrist roll turns all the way round, so it needs nothing.",
            recorded_ranges={
                motor: {"min": pos, "max": pos, "current": pos}
                for motor, pos in self._start_positions.items()
            },
        )

        self._recording_active = True
        prev_positions: dict[str, int] = dict(self._start_positions)
        failed_reads = 0

        # Record positions until user completes step
        while not self._step_complete.is_set() and not self.stop_calibration:
            try:
                # Try reading positions with retry on port contention
                positions = None
                for attempt in range(3):  # Try up to 3 times
                    try:
                        positions = self.device.bus.sync_read("Present_Position", normalize=False)
                        break  # Success, exit retry loop
                    except Exception as read_error:
                        if "Port is in use" in str(read_error) and attempt < 2:
                            time.sleep(0.01)  # Short delay before retry
                            continue
                        else:
                            raise read_error  # Re-raise if not port contention or final attempt

                failed_reads = 0
                if positions:
                    # Validate the readings - filter out invalid/zero values
                    valid_positions = {}
                    for motor, pos in positions.items():
                        # Filter out clearly invalid readings (0, negative, or extreme values)
                        if _is_valid_position(pos):
                            valid_positions[motor] = pos
                        else:
                            logger.debug(f"Filtered invalid position for {motor}: {pos}")

                    # Only update if we have valid readings
                    if valid_positions:
                        for motor, pos in valid_positions.items():
                            if (
                                motor not in FULL_TURN_MOTORS
                                and motor in prev_positions
                                and abs(pos - prev_positions[motor]) > _MAX_POSITION_JUMP
                            ):
                                raise CalibrationDiscontinuityError(
                                    "Motor discontinuity detected. Make sure to start "
                                    "the calibration with the robot in a middle position "
                                    "- all joints in the middle of their ranges."
                                )
                            prev_positions[motor] = pos
                            if motor in self._mins:
                                self._mins[motor] = min(self._mins[motor], pos)
                                self._maxes[motor] = max(self._maxes[motor], pos)
                        self._publish_ranges(prev_positions)

                time.sleep(0.05)  # 20Hz update rate
            except CalibrationDiscontinuityError:
                raise
            except Exception as e:
                failed_reads += 1
                logger.warning(f"Error reading positions during recording ({failed_reads}): {e}")
                if failed_reads >= FAILED_READS_BEFORE_RECONNECT and not self.stop_calibration:
                    if not self._reconnect():
                        if self.stop_calibration:
                            break
                        raise ArmDidNotComeBackError(
                            f"The {self._label()} disconnected and did not come back. Check its USB cable at both "
                            "ends, then start calibration again."
                        ) from e
                    failed_reads = 0
                    prev_positions = {}
                    continue
                time.sleep(0.2)

        if self.stop_calibration:
            logger.info("Range recording step cancelled due to stop request")
            return

        # Log the final recorded ranges for debugging
        logger.info("Final recorded ranges:")
        for motor in self._mins:
            logger.info(
                f"  {motor}: min={self._mins[motor]}, max={self._maxes[motor]}, range={self._maxes[motor] - self._mins[motor]}"
            )

        # Validate ranges
        same_min_max = [
            motor
            for motor in self._mins
            if motor not in FULL_TURN_MOTORS and self._mins[motor] == self._maxes[motor]
        ]
        if same_min_max:
            raise ValueError(f"Some motors have the same min and max values: {same_min_max}")

        # Check for insufficient range movement (less than 100 motor steps)
        insufficient_range = []
        for motor in self._mins:
            range_diff = self._maxes[motor] - self._mins[motor]
            if motor not in FULL_TURN_MOTORS and range_diff < _MIN_CALIBRATION_RANGE:
                insufficient_range.append(f"{motor}: {range_diff}")

        if insufficient_range:
            logger.warning(
                f"Some motors may not have been moved through sufficient range: {insufficient_range}"
            )
            logger.warning("Consider moving all joints through their full range of motion during calibration")

        self._step_complete.clear()
        logger.info("Range recording step completed")

    def _complete_calibration(self):
        """Complete the calibration and save results"""
        logger.info("Completing calibration...")

        # Log motor information for debugging
        logger.info("Motor configuration:")
        for motor, m in self.device.bus.motors.items():
            logger.info(f"  {motor}: ID={m.id}, Model={m.model}")

        # Create calibration dict
        for motor in FULL_TURN_MOTORS:
            if motor in self._mins:
                self._mins[motor], self._maxes[motor] = _FULL_TURN_RANGE

        calibration = {}
        for motor, m in self.device.bus.motors.items():
            calibration[motor] = MotorCalibration(
                id=m.id,
                drive_mode=0,
                homing_offset=self._homing_offsets[motor],
                range_min=self._mins[motor],
                range_max=self._maxes[motor],
            )
            logger.info(
                f"Calibration for {motor}: "
                f"ID={m.id}, "
                f"homing_offset={self._homing_offsets[motor]}, "
                f"range_min={self._mins[motor]}, "
                f"range_max={self._maxes[motor]}"
            )

        self.device.calibration = calibration
        self._retry_after_reconnect(lambda: self.device.bus.write_calibration(calibration))
        self.device._save_calibration()
        logger.info(f"Calibration saved to {self.device.calibration_fpath}")
        self._record_on_robot()

    def _record_on_robot(self) -> None:
        """Success means the robot record names this calibration and the file is on disk, read back."""
        from .utils.config import (
            FOLLOWER_CONFIG_PATH,
            LEADER_CONFIG_PATH,
            get_robot_record,
            save_robot_record,
        )

        request = self._current_request
        label = self._label()
        if request is None or not request.robot_name:
            raise CalibrationNotSavedError(NO_ROBOT_MESSAGE)
        role = _role(request.device_type)
        config_name = f"{request.robot_name}.json"
        folder = FOLLOWER_CONFIG_PATH if role == "follower" else LEADER_CONFIG_PATH
        patch = {f"{role}_config": config_name}
        port = getattr(self.device.bus, "port", "") or request.port
        if port:
            patch[f"{role}_port"] = port
        try:
            saved = save_robot_record(request.robot_name, patch, allow_create=False)
        except Exception as exc:
            logger.error("Saving the %s calibration to robot %s failed: %s", label, request.robot_name, exc)
            raise CalibrationNotSavedError(
                f"The {label} was calibrated, but it could not be saved to this robot. Try again."
            ) from exc
        if not saved:
            raise CalibrationNotSavedError(DELETED_ROBOT_MESSAGE)
        record = get_robot_record(request.robot_name) or {}
        on_disk = os.path.isfile(os.path.join(folder, config_name))
        if record.get(f"{role}_config") != config_name or not on_disk:
            logger.error(
                "Calibration check failed for %s: record has %r, file on disk %s",
                request.robot_name,
                record.get(f"{role}_config"),
                on_disk,
            )
            raise CalibrationNotSavedError(
                f"The {label} was calibrated, but it could not be saved to this robot. Try again."
            )
        logger.info("Robot %s now has its %s calibration (%s)", request.robot_name, role, config_name)

    def _cleanup_and_finish(self, message: str, status: str = "completed"):
        """Clean up and finish calibration"""
        self._cleanup_device()
        self._recording_active = False
        self._update_status(calibration_active=False, status=status, message=message)

    def _cleanup_device(self):
        """Clean up device connection.

        Uses safe_disconnect_device so a failed disconnect (flaky USB/serial)
        force-releases the port/cameras instead of leaving the device busy and
        blocking the next calibration/teleop/record run.
        """
        if self.device:
            logger.info("Disconnecting device...")
            safe_disconnect_device(self.device, logger, context="calibration cleanup")
            self.device = None


# Global calibration manager instance
calibration_manager = CalibrationManager()
