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
"""Tests for lelab.calibrate — manager initial state and request schema."""

from __future__ import annotations

import pytest


@pytest.mark.parametrize(
    "pos,expected",
    [
        (-5, False),  # negative — bad frame
        (0, False),  # lower bound is exclusive (old check: pos > 0)
        (1, True),
        (100, True),
        (2000, True),
        (4095, True),  # encoder max
        (4999, True),
        (5000, False),  # upper bound is exclusive (old check: pos < 5000)
        (6000, False),  # extreme — bad frame
    ],
)
def test_is_valid_position_boundaries(pos, expected) -> None:
    """Pins the plausible-encoder-range filter that replaced three duplicated
    inline `pos > 0 and pos < 5000` checks. Boundaries are exclusive on both ends."""
    from lelab.calibrate import _is_valid_position

    assert _is_valid_position(pos) is expected


def test_calibration_status_defaults_to_idle() -> None:
    from lelab.calibrate import CalibrationStatus

    status = CalibrationStatus()
    assert status.calibration_active is False
    assert status.status == "idle"
    assert status.device_type is None
    assert status.error is None
    assert status.step == 0


def test_calibration_request_dataclass_round_trip() -> None:
    from lelab.calibrate import CalibrationRequest

    req = CalibrationRequest(
        device_type="teleop",
        port="/dev/ttyUSB0",
        config_file="my_calib",
    )
    assert req.device_type == "teleop"
    assert req.port == "/dev/ttyUSB0"
    assert req.config_file == "my_calib"
    assert req.robot_name is None


def test_calibration_manager_starts_idle() -> None:
    from lelab.calibrate import CalibrationManager

    mgr = CalibrationManager()
    assert mgr.status.calibration_active is False
    assert mgr.status.status == "idle"
    assert mgr.device is None
    assert mgr.calibration_thread is None


def test_calibration_manager_get_status_when_idle_returns_status_object() -> None:
    from lelab.calibrate import CalibrationManager, CalibrationStatus

    mgr = CalibrationManager()
    s = mgr.get_status()
    assert isinstance(s, CalibrationStatus)
    assert s.status == "idle"


def test_calibration_manager_rejects_double_start_via_message() -> None:
    """When calibration_active is True, start_calibration returns success=False."""
    from lelab.calibrate import CalibrationManager, CalibrationRequest

    mgr = CalibrationManager()
    mgr.status.calibration_active = True  # simulate already running

    result = mgr.start_calibration(
        CalibrationRequest(device_type="teleop", port="/dev/null", config_file="x")
    )
    assert result.get("success") is False
    assert "already" in result.get("message", "").lower()


def test_cleanup_device_force_releases_and_clears_when_disconnect_fails() -> None:
    """A failed device.disconnect() must still force-close the port and clear the
    device handle — otherwise the COM port stays busy and blocks the next run."""
    from lelab.calibrate import CalibrationManager

    class PortHandler:
        def __init__(self) -> None:
            self.closed = False

        def closePort(self) -> None:  # noqa: N802 - mirrors LeRobot port handler API
            self.closed = True

    class Device:
        def __init__(self) -> None:
            self.bus = type("Bus", (), {"port_handler": PortHandler()})()

        def disconnect(self) -> None:
            raise RuntimeError("Failed to write 'Torque_Enable' on id_=6")

    mgr = CalibrationManager()
    device = Device()
    mgr.device = device

    mgr._cleanup_device()

    assert device.bus.port_handler.closed is True  # force-released despite failure
    assert mgr.device is None  # handle cleared so a new calibration can start


def test_a_missing_motor_names_the_arm_and_the_joint() -> None:
    from lelab.calibrate import explain_calibration_error

    raw = "FeetechMotorsBus motor check failed on port 'COM5':\n\nMissing motor IDs:\n  - 4 (expected model: 777)"
    text = explain_calibration_error(RuntimeError(raw), "follower arm")

    assert text == "The follower arm's wrist flex motor is not responding. Check the cable going into it."


def test_a_calibration_error_never_shows_a_port() -> None:
    from lelab.calibrate import explain_calibration_error

    text = explain_calibration_error(
        ConnectionError("could not open port COM5: Access is denied."), "leader arm"
    )
    assert "COM" not in text and "leader arm" in text


def test_other_calibration_errors_pass_through() -> None:
    from lelab.calibrate import explain_calibration_error

    assert explain_calibration_error(ValueError("bad range")) == "bad range"


class _SweepingBus:
    """Joints that sweep a scripted path, one reading per sync_read, like a student moving the arm."""

    def __init__(self, frames: list[dict[str, int]], on_last=None) -> None:
        self.frames = frames
        self.reads = 0
        self.on_last = on_last

    def sync_read(self, data_name: str, normalize: bool = True) -> dict[str, int]:
        frame = self.frames[min(self.reads, len(self.frames) - 1)]
        self.reads += 1
        if self.reads >= len(self.frames) and self.on_last:
            self.on_last()
        return dict(frame)


def _manager_reading(frames: list[dict[str, int]]):
    from types import SimpleNamespace

    from lelab.calibrate import CalibrationManager

    mgr = CalibrationManager()
    bus = _SweepingBus(frames, on_last=mgr._step_complete.set)
    mgr.device = SimpleNamespace(bus=bus, is_connected=True)
    return mgr, bus


def test_the_screen_sees_every_reading_not_just_the_ones_it_polls(monkeypatch) -> None:
    from lelab import calibrate

    monkeypatch.setattr(calibrate.time, "sleep", lambda s: None)
    frames = [{"elbow_flex": p, "wrist_roll": 2048} for p in (2048, 1500, 900, 1600, 2900, 3000, 2048)]
    mgr, bus = _manager_reading(frames)
    mgr._update_status(status="recording")
    published: list[dict] = []
    real_publish = mgr._publish_ranges

    def spy(current):
        real_publish(current)
        published.append(dict(mgr.status.recorded_ranges))

    monkeypatch.setattr(mgr, "_publish_ranges", spy)
    mgr._step_range_recording()

    final = published[-1]["elbow_flex"]
    assert (final["min"], final["max"]) == (900, 3000)
    reads_before = bus.reads
    mgr.get_status()
    assert bus.reads == reads_before


def test_turning_the_wrist_roll_past_the_end_is_not_an_error(monkeypatch) -> None:
    from lelab import calibrate

    monkeypatch.setattr(calibrate.time, "sleep", lambda s: None)
    frames = [
        {"elbow_flex": p, "wrist_roll": r} for p, r in ((2048, 3900), (900, 4050), (2000, 40), (3000, 200))
    ]
    mgr, _ = _manager_reading(frames)
    mgr._update_status(status="recording")
    mgr._step_range_recording()
    assert mgr._mins["elbow_flex"] == 900


def test_a_wrist_roll_nobody_turned_is_saved_as_a_full_turn(monkeypatch) -> None:
    from lelab import calibrate

    monkeypatch.setattr(calibrate.time, "sleep", lambda s: None)
    frames = [{"elbow_flex": p, "wrist_roll": 2048} for p in (2048, 900, 2000, 3000)]
    mgr, _ = _manager_reading(frames)
    mgr._update_status(status="recording")
    mgr._step_range_recording()

    saved = {}
    motors = {
        "elbow_flex": type("M", (), {"id": 3, "model": "sts3215"})(),
        "wrist_roll": type("M", (), {"id": 5, "model": "sts3215"})(),
    }
    mgr.device.bus.motors = motors
    mgr.device.bus.write_calibration = lambda calibration: saved.update(calibration)
    mgr.device._save_calibration = lambda: None
    mgr.device.calibration_fpath = "x"
    mgr._homing_offsets = {"elbow_flex": 0, "wrist_roll": 0}
    mgr._current_request = None
    mgr._complete_calibration()
    assert (saved["wrist_roll"].range_min, saved["wrist_roll"].range_max) == (0, 4095)
    assert (saved["elbow_flex"].range_min, saved["elbow_flex"].range_max) == (900, 3000)
