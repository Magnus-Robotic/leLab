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


@pytest.fixture
def bench(tmp_lerobot_home, monkeypatch):
    from lelab.utils import config

    robots = tmp_lerobot_home / "robots"
    robots.mkdir()
    monkeypatch.setattr(config, "ROBOTS_PATH", str(robots))
    config.save_robot_record("bench", {}, allow_create=True)
    return config


def _ready_to_save(mgr, device_type: str = "teleop", writes_file: bool = True) -> dict:
    from pathlib import Path

    from lelab.calibrate import CalibrationRequest
    from lelab.utils import config

    saved: dict = {}
    folder = config.LEADER_CONFIG_PATH if device_type == "teleop" else config.FOLLOWER_CONFIG_PATH
    mgr._current_request = CalibrationRequest(
        device_type=device_type, port="COM5", config_file="bench", robot_name="bench"
    )
    mgr.device.bus.motors = {
        "elbow_flex": type("M", (), {"id": 3, "model": "sts3215"})(),
        "wrist_roll": type("M", (), {"id": 5, "model": "sts3215"})(),
    }
    mgr.device.bus.write_calibration = lambda calibration: saved.update(calibration)
    mgr.device._save_calibration = lambda: writes_file and Path(folder, "bench.json").write_text("{}")
    mgr.device.calibration_fpath = Path(folder, "bench.json")
    mgr._homing_offsets = {"elbow_flex": 0, "wrist_roll": 0}
    return saved


def _recorded(monkeypatch, frames):
    from lelab import calibrate

    monkeypatch.setattr(calibrate.time, "sleep", lambda s: None)
    mgr, bus = _manager_reading(frames)
    mgr._update_status(status="recording")
    mgr._step_range_recording()
    return mgr, bus


def test_a_wrist_roll_nobody_turned_is_saved_as_a_full_turn(monkeypatch, bench) -> None:
    mgr, _ = _recorded(monkeypatch, [{"elbow_flex": p, "wrist_roll": 2048} for p in (2048, 900, 2000, 3000)])
    saved = _ready_to_save(mgr)
    mgr._complete_calibration()
    assert (saved["wrist_roll"].range_min, saved["wrist_roll"].range_max) == (0, 4095)
    assert (saved["elbow_flex"].range_min, saved["elbow_flex"].range_max) == (900, 3000)


def test_success_means_the_robot_record_has_the_calibration(monkeypatch, bench) -> None:
    mgr, _ = _recorded(monkeypatch, [{"elbow_flex": p, "wrist_roll": 2048} for p in (2048, 900, 2000, 3000)])
    _ready_to_save(mgr, device_type="robot")
    mgr._complete_calibration()
    record = bench.get_robot_record("bench")
    assert record["follower_config"] == "bench.json"
    assert record["follower_port"] == "COM5"


def test_a_robot_deleted_during_calibration_is_an_error_not_a_success(monkeypatch, bench) -> None:
    from lelab.calibrate import DELETED_ROBOT_MESSAGE, CalibrationNotSavedError

    mgr, _ = _recorded(monkeypatch, [{"elbow_flex": p, "wrist_roll": 2048} for p in (2048, 900, 2000, 3000)])
    _ready_to_save(mgr)
    bench.delete_robot_record("bench")
    with pytest.raises(CalibrationNotSavedError, match=DELETED_ROBOT_MESSAGE):
        mgr._complete_calibration()


def test_a_calibration_file_that_never_reached_disk_is_an_error(monkeypatch, bench) -> None:
    from lelab.calibrate import CalibrationNotSavedError

    mgr, _ = _recorded(monkeypatch, [{"elbow_flex": p, "wrist_roll": 2048} for p in (2048, 900, 2000, 3000)])
    _ready_to_save(mgr, writes_file=False)
    with pytest.raises(CalibrationNotSavedError, match="could not be saved"):
        mgr._complete_calibration()


def test_a_failing_record_write_is_an_error(monkeypatch, bench) -> None:
    from lelab.calibrate import CalibrationNotSavedError

    mgr, _ = _recorded(monkeypatch, [{"elbow_flex": p, "wrist_roll": 2048} for p in (2048, 900, 2000, 3000)])
    _ready_to_save(mgr)

    def broken(*args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(bench, "save_robot_record", broken)
    with pytest.raises(CalibrationNotSavedError, match="could not be saved to this robot"):
        mgr._complete_calibration()


def test_calibration_without_a_robot_is_refused() -> None:
    from lelab.calibrate import NO_ROBOT_MESSAGE, CalibrationManager, CalibrationRequest

    result = CalibrationManager().start_calibration(
        CalibrationRequest(device_type="teleop", port="COM5", config_file="old")
    )
    assert result == {"success": False, "message": NO_ROBOT_MESSAGE}


def test_calibration_of_a_deleted_robot_is_refused(bench) -> None:
    from lelab.calibrate import DELETED_ROBOT_MESSAGE, CalibrationManager, CalibrationRequest

    result = CalibrationManager().start_calibration(
        CalibrationRequest(device_type="teleop", port="COM5", config_file="gone", robot_name="gone")
    )
    assert result == {"success": False, "message": DELETED_ROBOT_MESSAGE}


def test_the_calibration_file_is_named_after_the_robot(bench, monkeypatch) -> None:
    from lelab import calibrate, hardware

    started = {}
    monkeypatch.setattr(hardware, "preflight_arms", lambda arms: None)
    monkeypatch.setattr(
        calibrate.CalibrationManager,
        "_calibration_worker",
        lambda self, request: started.update(file=request.config_file),
    )
    mgr = calibrate.CalibrationManager()
    request = calibrate.CalibrationRequest(
        device_type="robot", port="COM5", config_file="a-deleted-robot", robot_name="bench"
    )
    assert mgr.start_calibration(request)["success"] is True
    mgr.calibration_thread.join(timeout=2)
    assert started["file"] == "bench"


class _DroppingBus:
    """A USB adapter that drops mid-sweep and comes back on a new port, like Windows renumbering it."""

    def __init__(self, sweep: list[int], drop_after: int) -> None:
        self.sweep = sweep
        self.drop_after = drop_after
        self.reads = 0
        self.port = "COM5"
        self.alive = True
        self.torque_off = 0
        outer = self

        class Handler:
            def closePort(self) -> None:  # noqa: N802 - mirrors the SCServo port handler
                outer.alive = False

            def setPortName(self, name: str) -> None:  # noqa: N802 - mirrors the SCServo port handler
                outer.port = name

        self.port_handler = Handler()

    def connect(self, handshake: bool = True) -> None:
        if self.port != "COM9":
            raise ConnectionError(f"Could not connect on port '{self.port}'")
        self.alive = True

    def disable_torque(self, motors=None) -> None:
        self.torque_off += 1

    def sync_read(self, data_name: str, normalize: bool = True) -> dict[str, int]:
        self.reads += 1
        if self.reads == self.drop_after:
            self.alive = False
        if not self.alive:
            raise ConnectionError("Failed to sync read 'Present_Position': [TxRxResult] Port is not open")
        position = self.sweep.pop(0) if self.sweep else 2048
        if not self.sweep and self.on_done:
            self.on_done()
        return {"elbow_flex": position, "wrist_roll": 2048}

    on_done = None


def _robot_on_com9(bench, monkeypatch):
    from dataclasses import dataclass

    from lelab import arms

    @dataclass
    class Port:
        device: str
        vid: int = 0x1A86
        pid: int = 0x55D3
        serial_number: str = "LEAD"
        location: str = "1-2"

    bench.save_robot_record("bench", {"leader_serial": "LEAD", "leader_port": "COM5"}, allow_create=False)
    monkeypatch.setattr(arms, "_comports", lambda: [Port("COM9")])


def test_a_usb_dropout_mid_sweep_reconnects_and_keeps_the_range(monkeypatch, bench) -> None:
    from types import SimpleNamespace

    from lelab import calibrate

    monkeypatch.setattr(calibrate.time, "sleep", lambda s: None)
    _robot_on_com9(bench, monkeypatch)
    mgr = calibrate.CalibrationManager()
    mgr._current_request = calibrate.CalibrationRequest(
        device_type="teleop", port="COM5", config_file="bench", robot_name="bench"
    )
    bus = _DroppingBus(sweep=[2048, 1500, 900, 900, 1500, 2200, 3000], drop_after=4)
    bus.on_done = mgr._step_complete.set
    mgr.device = SimpleNamespace(bus=bus, is_connected=True)
    mgr._update_status(status="recording")

    mgr._step_range_recording()

    assert (mgr._mins["elbow_flex"], mgr._maxes["elbow_flex"]) == (900, 3000)
    assert bus.port == "COM9"
    assert bus.torque_off >= 1
    assert mgr.status.reconnecting is False


def test_an_arm_that_never_comes_back_ends_with_a_plain_message(monkeypatch, bench) -> None:
    from types import SimpleNamespace

    from lelab import arms, calibrate

    monkeypatch.setattr(calibrate.time, "sleep", lambda s: None)
    monkeypatch.setattr(calibrate, "RECONNECT_WAIT_S", 0.05)
    monkeypatch.setattr(arms, "_comports", lambda: [])
    mgr = calibrate.CalibrationManager()
    mgr._current_request = calibrate.CalibrationRequest(
        device_type="robot", port="COM5", config_file="bench", robot_name="bench"
    )
    bus = _DroppingBus(sweep=[2048, 1500, 900], drop_after=2)
    mgr.device = SimpleNamespace(bus=bus, is_connected=True)
    mgr._update_status(status="recording")

    with pytest.raises(calibrate.ArmDidNotComeBackError) as raised:
        mgr._step_range_recording()
    assert str(raised.value).startswith("The follower arm disconnected and did not come back.")
    assert "COM" not in str(raised.value)


def test_stop_with_nothing_running_still_frees_the_port() -> None:
    from lelab import calibrate
    from lelab.utils.devices import held_ports, hold_device

    class Handler:
        closed = False

        def closePort(self) -> None:  # noqa: N802 - mirrors the SCServo port handler
            Handler.closed = True

    hold_device(
        type(
            "Arm", (), {"bus": type("Bus", (), {"port": "COM5", "port_handler": Handler()})(), "cameras": {}}
        )(),
        "calibration",
    )
    result = calibrate.CalibrationManager().stop_calibration_process()
    assert result["success"] is True
    assert "COM5" not in held_ports()
    assert Handler.closed is True
    assert calibrate.CalibrationManager().stop_calibration_process()["success"] is True
