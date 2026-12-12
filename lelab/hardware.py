from __future__ import annotations

import logging
import platform
import re
import subprocess
import time
from contextlib import suppress
from typing import Any

from .utils.devices import held_ports, release_held_devices

logger = logging.getLogger(__name__)

SO101_MOTORS: dict[int, tuple[str, str]] = {
    1: ("shoulder_pan", "shoulder pan"),
    2: ("shoulder_lift", "shoulder lift"),
    3: ("elbow_flex", "elbow flex"),
    4: ("wrist_flex", "wrist flex"),
    5: ("wrist_roll", "wrist roll"),
    6: ("gripper", "gripper"),
}
GRIPPER_ID = 6
PING_RETRIES = 2
RESET_WAIT_S = 3.0
RESET_MESSAGE = "Stopped by Reset hardware connection."
USB_ERROR_CACHE_S = 10.0
CABLE_MESSAGE = (
    "A USB device failed to start. Try a different cable, or plug it directly into the computer "
    "rather than a hub."
)

_BUSY_MARKERS = (
    "access is denied",
    "permission denied",
    "resource busy",
    "errno 16",
    "being used",
    "permissionerror",
)
_MISSING_MARKERS = (
    "filenotfounderror",
    "no such file",
    "cannot find the file",
    "could not find",
    "the system cannot find",
    "does not exist",
)
_UNPACK_MARKERS = ("not enough values to unpack", "too many values to unpack")
_PORT_NAMES = re.compile(r"(\bCOM\d+\b|/dev/[\w.\-/]+)", re.IGNORECASE)
_usb_error_cache: tuple[float, list[str]] = (0.0, [])


def _error_chain_text(exc: BaseException) -> str:
    parts: list[str] = []
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        parts.append(f"{type(current).__name__}: {current}")
        current = current.__cause__ or current.__context__
    return "\n".join(parts)


def _joined(names: list[str]) -> str:
    if len(names) == 1:
        return names[0]
    return ", ".join(names[:-1]) + " and " + names[-1]


def not_responding_message(label: str) -> str:
    return f"The {label} is connected but not responding. Check that its power supply is plugged in and switched on."


def missing_motor_message(label: str, missing: list[int]) -> str:
    """Name the joint, never the motor number: a student can find a gripper, not a 6."""
    if len(missing) >= len(SO101_MOTORS):
        return not_responding_message(label)
    if missing == [GRIPPER_ID]:
        return f"The {label} is missing its gripper motor. Check the cable between the last two joints."
    names = [SO101_MOTORS[i][1] for i in missing if i in SO101_MOTORS]
    if len(names) == 1:
        return f"The {label}'s {names[0]} motor is not responding. Check the cable going into it."
    return f"The {label}'s {_joined(names)} motors are not responding. Check the cables going into them."


def usb_devices_in_error() -> list[str]:
    """USB devices Windows could not start (a bad cable shows up as one). Empty elsewhere."""
    global _usb_error_cache
    if platform.system() != "Windows":
        return []
    checked_at, names = _usb_error_cache
    if time.time() - checked_at < USB_ERROR_CACHE_S:
        return names
    script = (
        "Get-CimInstance Win32_PnPEntity -Filter 'ConfigManagerErrorCode <> 0' | "
        "Where-Object { $_.PNPDeviceID -like 'USB*' } | ForEach-Object { $_.Name }"
    )
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
            capture_output=True,
            text=True,
            timeout=8,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).stdout
        names = [line.strip() for line in out.splitlines() if line.strip()]
    except Exception:
        names = []
    _usb_error_cache = (time.time(), names)
    return names


def not_connected_message(label: str) -> str:
    if usb_devices_in_error():
        return CABLE_MESSAGE
    return f"The {label} is not connected. Check its USB cable at both ends."


def busy_message(label: str, owner: str | None = None) -> str:
    if owner:
        return (
            f"Another task ({owner}) is still using the {label}. Stop it, or click Reset hardware "
            "connection, then try again."
        )
    return f"Another program is using the {label}. Close other robot programs, then try again."


def scrub_ports(text: str) -> str:
    return _PORT_NAMES.sub("its USB port", text)


def describe_hardware_error(exc: BaseException, label: str, port: str | None = None) -> str:
    """Name the arm, the part and the next action. Never a port: a student can't find COM3 on a bench."""
    detail = _error_chain_text(exc)
    logger.warning("%s problem: %s", label, detail)
    lowered = detail.lower()
    if "missing motor ids" in lowered or "motor check failed" in lowered:
        ids = sorted({int(n) for n in _ids_after(lowered, "missing motor ids")})
        if ids:
            return missing_motor_message(label, ids)
        return f"A motor on the {label} is not responding. Check the cables between the joints and its power."
    if any(marker in lowered for marker in _UNPACK_MARKERS):
        return f"A motor on the {label} is not responding. Check the cables between the joints and its power."
    if any(marker in lowered for marker in _BUSY_MARKERS):
        return busy_message(label, held_ports().get(port or ""))
    if any(marker in lowered for marker in _MISSING_MARKERS):
        return not_connected_message(label)
    plain = scrub_ports(str(exc).strip() or type(exc).__name__)
    return f"The {label} could not be used: {plain}"


def is_hardware_error(exc: BaseException) -> bool:
    lowered = _error_chain_text(exc).lower()
    markers = ("missing motor ids", "motor check failed", *_UNPACK_MARKERS, *_BUSY_MARKERS, *_MISSING_MARKERS)
    return any(marker in lowered for marker in markers) or "could not open port" in lowered


def _ids_after(text: str, marker: str) -> list[str]:
    start = text.find(marker)
    if start < 0:
        return []
    window = text[start + len(marker) : start + len(marker) + 200]
    return [m for m in re.findall(r"(?<![\w.])(\d{1,2})(?![\w.])", window) if 1 <= int(m) <= 6]


def _list_ports() -> list[str]:
    try:
        from serial.tools import list_ports

        return [p.device for p in list_ports.comports()]
    except Exception:
        return []


def _open_bus(port: str):
    from lerobot.motors import Motor, MotorNormMode
    from lerobot.motors.feetech import FeetechMotorsBus

    motors = {
        name: Motor(i, "sts3215", MotorNormMode.RANGE_M100_100) for i, (name, _) in SO101_MOTORS.items()
    }
    return FeetechMotorsBus(port=port, motors=motors)


def _owner_active(owner: str) -> bool:
    from . import arms, record, teleoperate
    from .calibrate import calibration_manager

    active = {
        "recording": record.recording_active,
        "teleoperation": teleoperate.teleoperation_active,
        "calibration": calibration_manager.status.calibration_active,
        arms.DETECTION_OWNER: arms.identify_active(),
    }
    return bool(active.get(owner, True))


def check_arm(port: str | None, label: str) -> dict[str, Any]:
    """Port exists, port is free, all six motors answer. Never leaves the port open."""
    result: dict[str, Any] = {"label": label, "port": port or "", "ok": False, "missing": [], "message": ""}
    if not port:
        result["message"] = not_connected_message(label)
        return result
    known = _list_ports()
    if known and port not in known:
        result["message"] = not_connected_message(label)
        return result
    owner = held_ports().get(port)
    if owner and not _owner_active(owner):
        logger.info("Releasing %s left open by a %s that is no longer running", label, owner)
        release_held_devices(logger, owner=owner)
        owner = held_ports().get(port)
    if owner:
        result["message"] = busy_message(label, owner)
        result["busy"] = True
        return result
    bus = None
    try:
        bus = _open_bus(port)
        bus.connect(handshake=False)
    except Exception as exc:
        result["message"] = describe_hardware_error(exc, label, port)
        _close_bus(bus)
        return result
    try:
        missing = [i for i in SO101_MOTORS if bus.ping(i, num_retry=PING_RETRIES) is None]
    except Exception as exc:
        result["message"] = describe_hardware_error(exc, label, port)
        return result
    finally:
        _close_bus(bus)
    result["missing"] = missing
    if missing:
        result["message"] = missing_motor_message(label, missing)
        return result
    result["ok"] = True
    result["message"] = "Connected. All 6 motors answered."
    return result


def _close_bus(bus) -> None:
    if bus is None:
        return
    handler = getattr(bus, "port_handler", None)
    if handler is not None:
        with suppress(Exception):
            handler.closePort()


def preflight_arms(arms: list[tuple[str | None, str]]) -> str | None:
    """The first reason one of these arms can't be used, or None when all are ready."""
    for port, label in arms:
        result = check_arm(port, label)
        if result.get("busy") and held_ports().get(port or ""):
            handle_reset_hardware()
            return f"Another task is still using the {label}. It has been stopped; try again."
        if not result["ok"]:
            logger.warning("Hardware check failed for %s on %s: %s", label, port, result["message"])
            return result["message"]
    return None


def _torch_status() -> dict[str, Any]:
    from .utils.system import detect_cuda_status

    status = detect_cuda_status()
    gpu_name = ""
    if status.get("cuda_available"):
        with suppress(Exception):
            import torch

            gpu_name = torch.cuda.get_device_name(0)
    if status.get("cuda_available"):
        state, text = "pass", f"Graphics card ready for training ({gpu_name or 'NVIDIA'})."
    elif status.get("mismatch"):
        state, text = (
            "warn",
            "This computer has an NVIDIA graphics card, but Magnus Lab can't use it. "
            "Run Start Magnus Lab again to reinstall, or train in Google Colab.",
        )
    else:
        state, text = "info", "No NVIDIA graphics card. Train in Google Colab."
    return {
        "state": state,
        "message": text,
        "torch_version": status.get("torch_version"),
        "gpu_name": gpu_name,
    }


USB_SUSPEND_QUERY = (
    "powercfg",
    "/query",
    "SCHEME_CURRENT",
    "2a737441-1930-4402-8d77-b2bebba308a3",
    "48e6b7a6-50f5-4782-a5d4-53bb8f07e226",
)
USB_POWER_SAVING_MESSAGE = (
    "Windows may switch off the arms' USB ports to save power, which makes an arm stop answering. "
    "Close Magnus Lab, run Start Magnus Lab again, and click Yes when Windows asks for permission."
)


def _usb_power_status() -> dict[str, Any] | None:
    """USB selective suspend on this power plan; only Windows has it."""
    if platform.system() != "Windows":
        return None
    try:
        out = subprocess.run(
            list(USB_SUSPEND_QUERY),
            capture_output=True,
            text=True,
            timeout=5,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).stdout
    except Exception:
        return None
    ac_dc = [int(value, 16) for value in re.findall(r"0x([0-9a-fA-F]{8})", out)][-2:]
    if len(ac_dc) < 2:
        return None
    if any(ac_dc):
        return {"state": "warn", "message": USB_POWER_SAVING_MESSAGE}
    return {"state": "pass", "message": "Windows keeps the arms' USB ports switched on."}


def _hf_status() -> dict[str, Any]:
    from .utils.hf_auth import handle_hf_auth_status

    with suppress(Exception):
        auth = handle_hf_auth_status()
        if auth.get("authenticated"):
            return {"state": "pass", "message": f"Connected as {auth['username']}."}
    return {
        "state": "warn",
        "message": "Not connected. You can still record; connect to upload and train.",
        "action": "connect_hf",
    }


def _sessions() -> dict[str, bool]:
    from . import record, rollout, teleoperate
    from .calibrate import calibration_manager

    return {
        "recording": bool(record.recording_active),
        "teleoperation": bool(teleoperate.teleoperation_active),
        "inference": bool(rollout.inference_active),
        "calibration": bool(calibration_manager.status.calibration_active),
    }


def handle_hardware_check(
    leader_port: str | None, follower_port: str | None, robot_name: str | None = None
) -> dict[str, Any]:
    from . import arms as arm_identity, record

    record.release_if_stuck()
    sessions = _sessions()
    if robot_name:
        today = arm_identity.current_ports(robot_name)
        if today is not None:
            leader_port, follower_port = today["leader"], today["follower"]
    arms = []
    for port, label in ((follower_port, "follower arm"), (leader_port, "leader arm")):
        if port is None:
            continue
        arms.append(check_arm(port, label))
    return {
        "torch": _torch_status(),
        "hf": _hf_status(),
        "arms": arms,
        "usb_power": _usb_power_status(),
        "sessions": sessions,
    }


def handle_reset_hardware() -> dict[str, Any]:
    """Stop every hardware session and free every port Magnus Lab holds, without a restart."""
    from . import record, rollout, teleoperate
    from .calibrate import calibration_manager

    stopped: list[str] = []
    if record.recording_active:
        record.request_stop_for_reset()
        stopped.append("recording")
    if teleoperate.teleoperation_active:
        teleoperate.request_stop_for_reset()
        stopped.append("teleoperation")
    if rollout.inference_active:
        with suppress(Exception):
            rollout.handle_stop_inference()
        stopped.append("inference")
    if calibration_manager.status.calibration_active:
        calibration_manager.stop_calibration = True
        calibration_manager._step_complete.set()
        stopped.append("calibration")

    deadline = time.time() + RESET_WAIT_S
    for thread in (
        record.recording_thread,
        teleoperate.teleoperation_thread,
        calibration_manager.calibration_thread,
    ):
        if thread is not None and thread.is_alive():
            thread.join(timeout=max(0.0, deadline - time.time()))

    freed = release_held_devices(logger)
    record.abandon_session(RESET_MESSAGE)
    teleoperate.abandon_session()
    if calibration_manager.status.calibration_active:
        with suppress(Exception):
            calibration_manager._cleanup_and_finish("Calibration stopped", status="idle")

    logger.info("Hardware reset: stopped %s, freed ports %s", stopped or "nothing", freed or "none")
    if freed:
        message = "The arms are free. You can start again."
    elif stopped:
        message = "Stopped. You can start again."
    else:
        message = "Nothing was holding the arms. If an arm still won't connect, unplug its USB cable and plug it back in."
    return {"success": True, "stopped": stopped, "freed_ports": sorted(set(freed)), "message": message}
