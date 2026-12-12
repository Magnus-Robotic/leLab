from __future__ import annotations

import threading
import time

import pytest


class _PortHandler:
    def __init__(self) -> None:
        self.closed = False

    def clearPort(self) -> None:  # noqa: N802 - mirrors LeRobot port handler API
        pass

    def closePort(self) -> None:  # noqa: N802 - mirrors LeRobot port handler API
        self.closed = True


class _Arm:
    def __init__(self, port: str) -> None:
        self.bus = type("Bus", (), {"port": port, "port_handler": _PortHandler()})()
        self.cameras: dict = {}

    def disconnect(self) -> None:
        raise RuntimeError("Failed to write 'Torque_Enable' on id_=6")


class _Bus:
    def __init__(self, answering: set[int]) -> None:
        self.answering = answering
        self.port_handler = _PortHandler()

    def connect(self, handshake: bool = True) -> None:
        pass

    def ping(self, motor: int, num_retry: int = 0) -> int | None:
        return 777 if motor in self.answering else None


@pytest.fixture(autouse=True)
def _clean_state():
    from lelab import record, teleoperate
    from lelab.utils import devices

    devices._held.clear()
    yield
    devices._held.clear()
    record.recording_active = False
    record._preparing_since = None
    record.recording_events = None
    record.recording_thread = None
    teleoperate.teleoperation_active = False
    teleoperate.teleoperation_thread = None


def test_a_missing_gripper_is_named():
    from lelab.hardware import missing_motor_message

    assert missing_motor_message("follower arm", [6]) == (
        "The follower arm is missing its gripper motor. Check the cable between the last two joints."
    )


def test_other_missing_joints_are_named_not_numbered():
    from lelab.hardware import missing_motor_message

    text = missing_motor_message("leader arm", [3, 4])
    assert "elbow flex and wrist flex motors" in text
    assert "3" not in text and "ID" not in text


def test_no_motor_answering_points_at_power():
    from lelab.hardware import missing_motor_message

    assert missing_motor_message("leader arm", [1, 2, 3, 4, 5, 6]) == (
        "The leader arm is connected but not responding. Check that its power supply is plugged in and switched on."
    )


def test_lerobots_missing_motor_error_becomes_plain_words():
    from lelab.hardware import describe_hardware_error

    exc = RuntimeError("Missing motor IDs:\n  - 6 (expected model: 777)\n\nFull expected motor list")
    text = describe_hardware_error(exc, "follower arm", "COM5")
    assert (
        text == "The follower arm is missing its gripper motor. Check the cable between the last two joints."
    )


def test_a_busy_port_names_the_arm_not_the_port():
    from lelab.hardware import describe_hardware_error

    cause = PermissionError(13, "Access is denied.")
    exc = ConnectionError("Could not connect on port 'COM5'.")
    exc.__cause__ = cause
    text = describe_hardware_error(exc, "leader arm", "COM5")
    assert text == "Another program is using the leader arm. Close other robot programs, then try again."


def test_an_arm_held_by_lelab_names_the_task():
    from lelab.hardware import busy_message
    from lelab.utils.devices import hold_device

    hold_device(_Arm("COM7"), "recording")
    text = busy_message("follower arm", "recording")
    assert "(recording) is still using the follower arm" in text and "Reset hardware connection" in text


def test_an_unplugged_arm_says_check_its_cable(monkeypatch):
    from lelab import hardware

    monkeypatch.setattr(hardware, "usb_devices_in_error", lambda: [])
    exc = ConnectionError("Could not connect on port 'COM9'")
    exc.__cause__ = FileNotFoundError(2, "The system cannot find the file specified.")
    assert hardware.describe_hardware_error(exc, "follower arm", "COM9") == (
        "The follower arm is not connected. Check its USB cable at both ends."
    )


def test_a_usb_device_that_failed_to_start_blames_the_cable(monkeypatch):
    from lelab import hardware

    monkeypatch.setattr(
        hardware, "usb_devices_in_error", lambda: ["Unknown USB Device (Device Descriptor Request Failed)"]
    )
    text = hardware.not_connected_message("follower arm")
    assert text.startswith("A USB device failed to start. Try a different cable")
    assert text != "The follower arm is not connected. Check its USB cable at both ends."


def test_an_unknown_error_never_shows_a_port():
    from lelab.hardware import describe_hardware_error

    text = describe_hardware_error(RuntimeError("Timed out on COM12 and /dev/ttyUSB0"), "leader arm")
    assert "COM" not in text and "/dev/" not in text
    assert text.startswith("The leader arm could not be used")


@pytest.mark.real_hardware_check
def test_a_leftover_task_holding_the_arm_is_stopped(monkeypatch):
    from lelab import hardware, teleoperate
    from lelab.utils.devices import held_ports, hold_device

    teleoperate.teleoperation_active = True
    hold_device(_Arm("COM5"), "teleoperation")
    monkeypatch.setattr(hardware, "_list_ports", lambda: ["COM5"])
    monkeypatch.setattr(hardware, "RESET_WAIT_S", 0.0)
    message = hardware.preflight_arms([("COM5", "follower arm")])
    assert message == "Another task is still using the follower arm. It has been stopped; try again."
    assert held_ports() == {}
    assert teleoperate.teleoperation_active is False


@pytest.mark.real_hardware_check
def test_a_port_left_open_by_a_finished_task_is_freed_quietly(monkeypatch):
    from lelab import hardware
    from lelab.utils.devices import held_ports, hold_device

    hold_device(_Arm("COM5"), "teleoperation")
    monkeypatch.setattr(hardware, "_list_ports", lambda: ["COM5"])
    monkeypatch.setattr(hardware, "_open_bus", lambda port: _Bus(answering={1, 2, 3, 4, 5, 6}))
    assert hardware.check_arm("COM5", "follower arm")["ok"] is True
    assert held_ports() == {}


@pytest.mark.real_hardware_check
def test_check_arm_reports_the_motor_that_did_not_answer(monkeypatch):
    from lelab import hardware

    bus = _Bus(answering={1, 2, 3, 4, 5})
    monkeypatch.setattr(hardware, "_list_ports", lambda: ["COM5"])
    monkeypatch.setattr(hardware, "_open_bus", lambda port: bus)
    result = hardware.check_arm("COM5", "follower arm")
    assert result["ok"] is False
    assert result["missing"] == [6]
    assert "missing its gripper motor" in result["message"]
    assert bus.port_handler.closed is True


@pytest.mark.real_hardware_check
def test_check_arm_passes_when_all_six_answer(monkeypatch):
    from lelab import hardware

    bus = _Bus(answering={1, 2, 3, 4, 5, 6})
    monkeypatch.setattr(hardware, "_list_ports", lambda: ["COM5"])
    monkeypatch.setattr(hardware, "_open_bus", lambda port: bus)
    assert hardware.check_arm("COM5", "follower arm")["ok"] is True
    assert bus.port_handler.closed is True


@pytest.mark.real_hardware_check
def test_check_arm_never_opens_a_port_lelab_already_holds(monkeypatch):
    from lelab import hardware, teleoperate
    from lelab.utils.devices import hold_device

    teleoperate.teleoperation_active = True
    hold_device(_Arm("COM5"), "teleoperation")
    monkeypatch.setattr(hardware, "_list_ports", lambda: ["COM5"])
    monkeypatch.setattr(hardware, "_open_bus", lambda port: pytest.fail("opened a held port"))
    result = hardware.check_arm("COM5", "follower arm")
    assert result["ok"] is False and result["busy"] is True


@pytest.mark.real_hardware_check
def test_check_arm_with_an_unplugged_port(monkeypatch):
    from lelab import hardware

    monkeypatch.setattr(hardware, "_list_ports", lambda: ["COM3"])
    monkeypatch.setattr(hardware, "_open_bus", lambda port: pytest.fail("opened a missing port"))
    monkeypatch.setattr(hardware, "usb_devices_in_error", lambda: [])
    message = hardware.check_arm("COM5", "follower arm")["message"]
    assert message == "The follower arm is not connected. Check its USB cable at both ends."


def test_a_recording_stuck_in_preparing_times_out_and_frees_its_arms():
    from lelab import record
    from lelab.utils.devices import held_ports, hold_device

    arm = _Arm("COM5")
    hold_device(arm, "recording")
    record.recording_active = True
    record.current_phase = "preparing"
    record._preparing_since = time.time() - record.PREPARING_LIMIT_S - 1
    record.recording_events = {"stop_recording": False, "exit_early": False}

    assert record.release_if_stuck() is True
    assert record.recording_active is False
    assert record.current_phase == "error"
    assert record.last_recording_info["error"] == record.STUCK_MESSAGE
    assert arm.bus.port_handler.closed is True
    assert held_ports() == {}
    assert record.recording_events["stop_recording"] is True


def test_a_recording_that_is_still_within_its_time_is_left_alone():
    from lelab import record

    record.recording_active = True
    record.current_phase = "preparing"
    record._preparing_since = time.time()
    assert record.release_if_stuck() is False
    assert record.recording_active is True


def test_a_running_recording_is_never_timed_out():
    from lelab import record

    record.recording_active = True
    record.current_phase = "recording"
    record._preparing_since = time.time() - 10_000
    assert record.release_if_stuck() is False


def test_status_polling_releases_a_stuck_recording():
    from lelab import record

    record.recording_active = True
    record.current_phase = "preparing"
    record._preparing_since = time.time() - record.PREPARING_LIMIT_S - 1
    status = record.handle_recording_status()
    assert status["recording_active"] is False
    assert status["session_ended"] is True


def test_reset_frees_a_stuck_teleoperation_and_its_ports():
    from lelab import hardware, teleoperate
    from lelab.utils.devices import held_ports, hold_device

    follower, leader = _Arm("COM5"), _Arm("COM6")
    hold_device(follower, "teleoperation")
    hold_device(leader, "teleoperation")
    teleoperate.teleoperation_active = True
    stuck = threading.Event()
    worker = threading.Thread(target=stuck.wait, args=(30,), daemon=True)
    worker.start()
    teleoperate.teleoperation_thread = worker
    before = teleoperate._session_id
    try:
        old_wait = hardware.RESET_WAIT_S
        hardware.RESET_WAIT_S = 0.1
        result = hardware.handle_reset_hardware()
    finally:
        hardware.RESET_WAIT_S = old_wait
        stuck.set()

    assert result["success"] is True
    assert result["stopped"] == ["teleoperation"]
    assert result["freed_ports"] == ["COM5", "COM6"]
    assert follower.bus.port_handler.closed and leader.bus.port_handler.closed
    assert teleoperate.teleoperation_active is False
    assert teleoperate._session_id == before + 1
    assert held_ports() == {}


def test_reset_with_nothing_running_says_so():
    from lelab.hardware import handle_reset_hardware

    result = handle_reset_hardware()
    assert (
        result["success"] is True and result["stopped"] == [] and "Nothing was holding" in result["message"]
    )


def test_stop_while_preparing_releases_a_hung_start(monkeypatch):
    from lelab import record
    from lelab.utils.devices import hold_device

    arm = _Arm("COM5")
    hold_device(arm, "recording")
    hung = threading.Event()
    worker = threading.Thread(target=hung.wait, args=(30,), daemon=True)
    worker.start()
    monkeypatch.setattr(record, "STOP_WHILE_PREPARING_WAIT_S", 0.1)
    record.recording_thread = worker
    record.recording_active = True
    record.current_phase = "preparing"
    record._preparing_since = time.time()
    record.recording_events = {"stop_recording": False, "exit_early": False}
    try:
        assert record.handle_stop_recording()["success"] is True
    finally:
        hung.set()
    assert record.recording_active is False
    assert arm.bus.port_handler.closed is True
    assert record.last_recording_info["error"] == "Stopped before recording began."


def test_teleop_start_stops_with_the_check_message(monkeypatch):
    from lelab import hardware, teleoperate

    monkeypatch.setattr(
        hardware,
        "preflight_arms",
        lambda arms: (
            "The follower arm is missing its gripper motor. Check the cable between the last two joints."
        ),
    )
    request = teleoperate.TeleoperateRequest(
        leader_port="COM6", follower_port="COM5", leader_config="l", follower_config="f"
    )
    result = teleoperate.handle_start_teleoperation(request)
    assert result == {
        "success": False,
        "message": "The follower arm is missing its gripper motor. Check the cable between the last two joints.",
    }
    assert teleoperate.teleoperation_active is False


def test_hardware_endpoints(client, monkeypatch):
    from lelab import hardware

    monkeypatch.setattr(hardware, "_torch_status", lambda: {"state": "pass", "message": "ok"})
    monkeypatch.setattr(hardware, "_hf_status", lambda: {"state": "warn", "message": "not signed in"})
    monkeypatch.setattr(hardware, "check_arm", lambda port, label: {"label": label, "port": port, "ok": True})
    body = client.get("/hardware/check", params={"leader_port": "COM6", "follower_port": "COM5"}).json()
    assert [a["label"] for a in body["arms"]] == ["follower arm", "leader arm"]
    assert body["torch"]["state"] == "pass" and body["hf"]["state"] == "warn"
    assert client.post("/hardware/reset").json()["success"] is True


_POWERCFG = """    Power Setting GUID: 48e6b7a6-50f5-4782-a5d4-53bb8f07e226  (USB selective suspend setting)
      Possible Setting Index: 000
      Possible Setting Index: 001
    Current AC Power Setting Index: 0x{ac:08x}
    Current DC Power Setting Index: 0x{dc:08x}
"""


@pytest.mark.parametrize(("ac", "dc", "state"), [(1, 1, "warn"), (0, 1, "warn"), (0, 0, "pass")])
def test_windows_usb_power_saving_is_reported(monkeypatch, ac, dc, state):
    from types import SimpleNamespace

    from lelab import hardware

    monkeypatch.setattr(hardware.platform, "system", lambda: "Windows")
    monkeypatch.setattr(
        hardware.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=_POWERCFG.format(ac=ac, dc=dc))
    )
    status = hardware._usb_power_status()
    assert status["state"] == state
    if state == "warn":
        assert "click Yes" in status["message"]


def test_usb_power_is_not_a_row_off_windows(monkeypatch):
    from lelab import hardware

    monkeypatch.setattr(hardware.platform, "system", lambda: "Darwin")
    assert hardware._usb_power_status() is None
