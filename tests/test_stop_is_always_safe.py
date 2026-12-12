from __future__ import annotations


class _Handler:
    def __init__(self) -> None:
        self.closed = False

    def closePort(self) -> None:  # noqa: N802 - mirrors the SCServo port handler
        self.closed = True


class _Arm:
    def __init__(self, port: str) -> None:
        self.bus = type("Bus", (), {"port": port, "port_handler": _Handler()})()
        self.cameras: dict = {}


def test_stop_recording_with_nothing_running_frees_a_leftover_port():
    from lelab import record
    from lelab.utils.devices import held_ports, hold_device

    record.recording_active = False
    record.recording_thread = None
    arm = _Arm("COM5")
    hold_device(arm, "recording")
    result = record.handle_stop_recording()
    assert result == {"success": True, "message": "Stopped. The arms are free."}
    assert arm.bus.port_handler.closed and held_ports() == {}
    assert record.handle_stop_recording() == {"success": True, "message": "Nothing to stop."}


def test_stop_teleoperation_with_nothing_running_frees_a_leftover_port():
    from lelab import teleoperate
    from lelab.utils.devices import held_ports, hold_device

    teleoperate.teleoperation_active = False
    teleoperate.teleoperation_thread = None
    arm = _Arm("COM6")
    hold_device(arm, "teleoperation")
    assert teleoperate.handle_stop_teleoperation()["success"] is True
    assert arm.bus.port_handler.closed and held_ports() == {}
    assert teleoperate.handle_stop_teleoperation()["success"] is True
