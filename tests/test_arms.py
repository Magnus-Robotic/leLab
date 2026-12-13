from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import pytest


@dataclass
class _Port:
    device: str
    vid: int | None
    pid: int | None = 0x7523
    serial_number: str | None = None
    location: str | None = None


class _PortHandler:
    def __init__(self) -> None:
        self.closed = False

    def clearPort(self) -> None:  # noqa: N802 - mirrors LeRobot port handler API
        pass

    def closePort(self) -> None:  # noqa: N802 - mirrors LeRobot port handler API
        self.closed = True


class _Bus:
    """A Feetech bus whose joints move when a test moves them."""

    def __init__(self, port: str, answering: set[int] | None = None) -> None:
        self.port = port
        self.answering = {1, 2, 3, 4, 5, 6} if answering is None else answering
        self.port_handler = _PortHandler()
        self.positions = dict.fromkeys(
            ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"), 2048
        )
        self.torque_off: list[str] = []

    def connect(self, handshake: bool = True) -> None:
        pass

    def broadcast_ping(self, num_retry: int = 0) -> dict[int, int]:
        return dict.fromkeys(self.answering, 777)

    def ping(self, motor: int, num_retry: int = 0) -> int | None:
        return 777 if motor in self.answering else None

    def disable_torque(self, names: list[str]) -> None:
        self.torque_off.extend(names)

    def sync_read(self, data_name: str, names: list[str], normalize: bool = True) -> dict[str, int]:
        return {n: self.positions[n] for n in names}

    def read(self, data_name: str, name: str, normalize: bool = True) -> int:
        return self.positions[name]


@pytest.fixture(autouse=True)
def _robots_in_tmp(tmp_lerobot_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from lelab import hardware
    from lelab.utils import config, devices

    robots_dir = tmp_lerobot_home / "robots"
    robots_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(config, "ROBOTS_PATH", str(robots_dir))
    monkeypatch.setattr(hardware, "usb_devices_in_error", lambda: [])
    devices._held.clear()
    yield
    devices._held.clear()


@pytest.fixture
def usb(monkeypatch: pytest.MonkeyPatch):
    """The USB adapters plugged in right now, and the buses behind them."""
    from lelab import arms, hardware

    state: dict = {"ports": [], "buses": {}}
    monkeypatch.setattr(arms, "_comports", lambda: list(state["ports"]))

    def open_bus(port: str) -> _Bus:
        return state["buses"].setdefault(port, _Bus(port, answering=set()))

    monkeypatch.setattr(hardware, "_open_bus", open_bus)
    return state


def _plug(usb, device: str, serial: str, answering: set[int] | None = None, location: str = "") -> _Bus:
    usb["ports"].append(
        _Port(device=device, vid=0x1A86, serial_number=serial, location=location or f"1-{device}")
    )
    bus = _Bus(device, answering)
    usb["buses"][device] = bus
    return bus


def _robot(**fields) -> dict:
    from lelab.utils import config

    config.save_robot_record("bench", fields, allow_create=True)
    return config.get_robot_record("bench")


def test_only_arm_adapters_are_listed(monkeypatch):
    from lelab import arms

    monkeypatch.setattr(
        arms,
        "_comports",
        lambda: [
            _Port("COM1", None, None),
            _Port("COM4", 0x2341, 0x0043, "ARDUINO"),
            _Port("COM5", 0x1A86, 0x55D3, "5A7C1234"),
            _Port("COM6", 0x0403, 0x6001, "FT1"),
            _Port("COM7", 0x10C4, 0xEA60, "CP1"),
        ],
    )
    assert [a.port for a in arms.list_adapters()] == ["COM5", "COM6", "COM7"]
    assert arms.list_adapters()[0].vid_pid == "1A86:55D3"


def test_two_adapters_with_the_same_serial_fall_back_to_the_usb_socket(monkeypatch):
    from lelab import arms

    monkeypatch.setattr(
        arms,
        "_comports",
        lambda: [
            _Port("COM5", 0x1A86, serial_number="0001", location="1-2"),
            _Port("COM6", 0x1A86, serial_number="0001", location="1-3"),
        ],
    )
    found = arms.list_adapters()
    assert [(a.serial, a.usb_location) for a in found] == [("", "1-2"), ("", "1-3")]
    assert found[0].key != found[1].key


def test_mac_lists_each_adapter_once(monkeypatch):
    from lelab import arms

    monkeypatch.setattr(
        arms,
        "_comports",
        lambda: [
            _Port("/dev/tty.usbmodem5A7C1", 0x1A86, serial_number="5A7C1", location="20-1"),
            _Port("/dev/cu.usbmodem5A7C1", 0x1A86, serial_number="5A7C1", location="20-1"),
        ],
    )
    assert [a.port for a in arms.list_adapters()] == ["/dev/cu.usbmodem5A7C1"]


def test_windows_renumbering_finds_the_same_arms_without_asking(usb):
    from lelab import arms
    from lelab.utils import config

    _robot(leader_serial="LEAD", follower_serial="FOLL", leader_port="COM3", follower_port="COM4")
    _plug(usb, "COM9", "FOLL")
    _plug(usb, "COM11", "LEAD")

    record = arms.resolve_robot("bench")
    assert (record["leader_port"], record["follower_port"]) == ("COM11", "COM9")
    assert config.get_robot_record("bench")["follower_port"] == "COM9"
    assert arms.arm_status("bench")["state"] == "ready"


def test_an_old_record_gains_serials_silently(usb):
    from lelab import arms
    from lelab.utils import config

    _robot(leader_port="COM3", follower_port="COM4")
    _plug(usb, "COM3", "LEAD")
    _plug(usb, "COM4", "FOLL")

    arms.resolve_robot("bench")
    saved = config.get_robot_record("bench")
    assert (saved["leader_serial"], saved["follower_serial"]) == ("LEAD", "FOLL")
    assert saved["leader_vid_pid"] == "1A86:7523"


def test_an_old_record_whose_ports_moved_goes_to_detection(usb):
    from lelab import arms

    _robot(leader_port="COM3", follower_port="COM4")
    _plug(usb, "COM7", "A")
    _plug(usb, "COM8", "B")
    status = arms.arm_status("bench")
    assert status["state"] == "needs_wiggle"
    assert status["message"] == "Take hold of the arm you will be moving, and wiggle it."


def test_a_stored_serial_is_never_matched_by_its_old_port(usb):
    from lelab import arms

    _robot(leader_serial="LEAD", follower_serial="FOLL", leader_port="COM3", follower_port="COM4")
    _plug(usb, "COM3", "SOMEONE-ELSE", answering=set())
    _plug(usb, "COM9", "LEAD")
    resolved, _ = arms.resolve(arms.config.get_robot_record("bench"), arms.list_adapters())
    assert resolved["follower"] is None
    assert resolved["leader"].port == "COM9"


def test_a_stale_port_that_now_belongs_to_the_other_arm_is_never_used(usb):
    from lelab import arms

    _robot(leader_serial="LEAD", follower_serial="FOLL", leader_port="COM3", follower_port="COM4")
    _plug(usb, "COM4", "LEAD")
    assert arms.current_ports("bench") == {"leader": "COM4", "follower": ""}


def test_an_arm_on_an_unusual_adapter_keeps_working_by_its_port(monkeypatch):
    from lelab import arms

    _robot(leader_port="COM3", follower_port="COM4")
    monkeypatch.setattr(
        arms, "_comports", lambda: [_Port("COM3", 0x2E8A, 0x000A), _Port("COM4", 0x2E8A, 0x000A)]
    )
    assert arms.current_ports("bench") == {"leader": "COM3", "follower": "COM4"}


def test_starting_teleop_uses_todays_ports(usb, monkeypatch):
    from lelab import hardware, teleoperate

    seen = {}
    monkeypatch.setattr(hardware, "preflight_arms", lambda pairs: seen.update(dict(pairs)) or "stop here")
    _robot(leader_serial="LEAD", follower_serial="FOLL", leader_port="COM3", follower_port="COM4")
    _plug(usb, "COM8", "FOLL")
    _plug(usb, "COM9", "LEAD")
    request = teleoperate.TeleoperateRequest(
        leader_port="COM3", follower_port="COM4", leader_config="l", follower_config="f", robot_name="bench"
    )
    teleoperate.handle_start_teleoperation(request)
    assert seen == {"COM8": "follower arm", "COM9": "leader arm"}


def test_an_unplugged_follower_is_named_without_a_port(usb):
    from lelab import arms

    _robot(leader_serial="LEAD", follower_serial="FOLL", leader_port="COM3", follower_port="COM4")
    _plug(usb, "COM3", "LEAD")
    status = arms.arm_status("bench")
    assert status["state"] == "missing"
    assert status["message"] == "The follower arm is not connected. Check its USB cable at both ends."
    assert "COM" not in str(status)


def test_an_arm_without_power_says_check_the_power(usb):
    from lelab import arms

    _robot(leader_serial="LEAD", follower_serial="FOLL")
    _plug(usb, "COM3", "LEAD")
    _plug(usb, "COM4", "OTHER", answering=set())
    status = arms.arm_status("bench")
    assert status["message"] == (
        "The follower arm is connected but not responding. Check that its power supply is plugged in and switched on."
    )


def test_a_replaced_adapter_becomes_the_missing_arm_and_says_so(usb):
    from lelab import arms
    from lelab.utils import config

    _robot(leader_serial="LEAD", follower_serial="OLD", leader_config="bench", follower_config="bench")
    _plug(usb, "COM3", "LEAD")
    _plug(usb, "COM4", "NEW")
    status = arms.arm_status("bench")
    assert status["state"] == "ready"
    assert status["note"] == "A new USB adapter was found. It is now the follower arm."
    assert config.get_robot_record("bench")["follower_serial"] == "NEW"


def test_one_arm_asks_which_it_is_and_remembers(usb):
    from lelab import arms
    from lelab.utils import config

    _robot()
    _plug(usb, "COM5", "ONLY")
    status = arms.arm_status("bench")
    assert status["state"] == "one_arm"
    assert status["message"] == "Only one arm is connected. Plug in the other, or carry on with this one."
    arms.assign("bench", status["candidate"], "follower")
    saved = config.get_robot_record("bench")
    assert (saved["follower_serial"], saved["follower_port"], saved["leader_serial"]) == ("ONLY", "COM5", "")


def test_nothing_plugged_in(usb):
    from lelab import arms

    _robot()
    assert arms.arm_status("bench")["message"] == arms.NO_ARMS_MESSAGE


def test_a_usb_device_that_failed_to_start_is_told_apart(usb, monkeypatch):
    from lelab import arms, hardware

    _robot(leader_serial="LEAD", follower_serial="FOLL")
    _plug(usb, "COM3", "LEAD")
    monkeypatch.setattr(
        hardware, "usb_devices_in_error", lambda: ["Unknown USB Device (Device Descriptor Request Failed)"]
    )
    message = arms.arm_status("bench")["message"]
    assert message.startswith("A USB device failed to start.")


def test_swap_is_one_call_and_drops_the_old_calibrations(usb):
    from lelab import arms
    from lelab.utils import config

    _robot(
        leader_serial="A",
        follower_serial="B",
        leader_port="COM3",
        follower_port="COM4",
        leader_config="x",
        follower_config="y",
    )
    _plug(usb, "COM3", "A")
    _plug(usb, "COM4", "B")
    status = arms.swap("bench")
    saved = config.get_robot_record("bench")
    assert (saved["leader_serial"], saved["follower_serial"]) == ("B", "A")
    assert (saved["leader_port"], saved["follower_port"]) == ("COM4", "COM3")
    assert saved["leader_config"] == "" and saved["follower_config"] == ""
    assert status["state"] == "ready"
    assert "Calibrate both arms again" in status["note"]


def test_roles_are_kept_per_robot(usb):
    from lelab import arms
    from lelab.utils import config

    config.save_robot_record("bench", {"leader_serial": "A", "follower_serial": "B"}, allow_create=True)
    config.save_robot_record("table", {"leader_serial": "C", "follower_serial": "D"}, allow_create=True)
    for port, serial in (("COM3", "A"), ("COM4", "B"), ("COM5", "C"), ("COM6", "D")):
        _plug(usb, port, serial)
    assert arms.arm_status("bench")["state"] == "ready"
    assert arms.arm_status("table")["state"] == "ready"
    assert config.get_robot_record("table")["leader_port"] == "COM5"


def test_the_arm_that_moved_clearly_more_is_picked():
    from lelab.arms import pick_moved

    assert pick_moved({"a": 2400.0, "b": 30.0}) == "a"
    assert pick_moved({"a": 2400.0, "b": 1500.0}) is None
    assert pick_moved({"a": 100.0, "b": 0.0}) is None
    assert pick_moved({}) is None


def test_joint_motion_survives_the_wrap_at_a_full_turn():
    from lelab.arms import Adapter, _Watch

    bus = _Bus("COM3")
    watch = _Watch(Adapter("COM3", "A", "", ""), bus, ["wrist_roll"])
    for raw in (4090, 4095, 3, 10):
        bus.positions["wrist_roll"] = raw
        watch.sample()
    assert watch.motion == 16


def _speed_up(monkeypatch):
    from lelab import arms

    monkeypatch.setattr(arms, "SETTLE_S", 0.05)
    monkeypatch.setattr(arms, "SAMPLE_INTERVAL_S", 0.01)


def _wait_for(predicate, timeout: float = 3.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline and not predicate():
        time.sleep(0.01)


def _wiggle(bus: _Bus, until) -> None:
    angle = 0
    while not until():
        angle = (angle + 400) % 3000
        bus.positions["shoulder_pan"] = 1000 + angle
        bus.positions["elbow_flex"] = 3000 - angle
        time.sleep(0.01)


def test_wiggling_the_leader_sets_both_roles_after_one_instruction(usb, monkeypatch):
    from lelab import arms
    from lelab.utils import config
    from lelab.utils.devices import held_ports

    _speed_up(monkeypatch)
    _robot()
    first = _plug(usb, "COM7", "AAA")
    second = _plug(usb, "COM8", "BBB")

    view = arms.start_identify("bench")
    assert view["message"] == "Take hold of the arm you will be moving, and wiggle it."
    _wait_for(lambda: arms.identify_status()["state"] == "waiting")
    _wiggle(second, until=lambda: arms.identify_status()["state"] != "waiting")
    arms._session.thread.join(timeout=2)

    assert arms.identify_status()["state"] == "done"
    saved = config.get_robot_record("bench")
    assert (saved["leader_serial"], saved["follower_serial"]) == ("BBB", "AAA")
    assert (saved["leader_port"], saved["follower_port"]) == ("COM8", "COM7")
    assert set(first.torque_off) == set(second.torque_off) == set(first.positions)
    assert first.port_handler.closed and second.port_handler.closed
    assert held_ports() == {}
    assert arms.arm_status("bench")["state"] == "ready"


def test_moving_both_arms_asks_again(usb, monkeypatch):
    from lelab import arms

    _speed_up(monkeypatch)
    monkeypatch.setattr(arms, "AMBIGUOUS_AFTER_S", 0.2)
    _robot()
    first = _plug(usb, "COM7", "AAA")
    second = _plug(usb, "COM8", "BBB")
    arms.start_identify("bench")
    _wait_for(lambda: arms.identify_status()["state"] == "waiting")

    deadline = time.time() + 0.6
    angle = 0
    while time.time() < deadline:
        angle = (angle + 300) % 2400
        first.positions["shoulder_pan"] = 1000 + angle
        second.positions["shoulder_pan"] = 1000 + angle
        time.sleep(0.01)
    status = arms.identify_status()
    arms.cancel_identify()

    assert status["state"] == "waiting"
    assert status["ambiguous"] is True
    assert status["message"] == arms.AMBIGUOUS_PROMPT


def test_arm_endpoints_never_show_a_port(client, usb, monkeypatch):
    from lelab.utils import config

    config.save_robot_record("bench", {"leader_serial": "LEAD", "follower_serial": "FOLL"}, allow_create=True)
    _plug(usb, "COM3", "LEAD")
    body = client.get("/robots/bench/arms").json()
    assert body["state"] == "missing"
    assert "COM" not in str(body)
    swapped = client.post("/robots/bench/arms/swap").json()
    assert "COM" not in str(swapped)
    assert client.get("/robots/nobody/arms").status_code == 404
    assert client.get("/arms/identify").json()["state"] in {"idle", "cancelled", "done", "failed"}


class _FlakyBroadcastBus(_Bus):
    """Broadcast ping finds nothing, as it often does on Windows, but every motor answers by name."""

    def broadcast_ping(self, num_retry: int = 0) -> dict[int, int] | None:
        return None


def test_the_wiggle_finds_arms_when_broadcast_ping_misses_them(usb):
    import time

    from lelab import arms

    _robot()
    for device, serial in (("COM7", "A"), ("COM8", "B")):
        _plug(usb, device, serial)
        usb["buses"][device] = _FlakyBroadcastBus(device)
    arms.start_identify("bench")
    deadline = time.time() + 5
    while arms.identify_status()["state"] == "starting" and time.time() < deadline:
        time.sleep(0.05)
    assert arms.identify_status()["state"] == "waiting", arms.identify_status()
    arms.cancel_identify()


def test_a_port_windows_has_not_let_go_of_yet_is_opened_on_a_retry(usb, monkeypatch):
    from lelab import arms, hardware

    bus = _Bus("COM7")
    calls = {"n": 0}

    def open_bus(port: str) -> _Bus:
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError("could not open port 'COM7': PermissionError(13, 'Access is denied.')")
        return bus

    monkeypatch.setattr(hardware, "_open_bus", open_bus)
    monkeypatch.setattr(arms, "REOPEN_WAIT_S", 0)
    assert arms.probe(arms.Adapter("COM7", "A", "1-1", "1a86:55d3")).ids == [1, 2, 3, 4, 5, 6]
