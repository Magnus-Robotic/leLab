from __future__ import annotations

import logging
import re
import time
from contextlib import suppress
from typing import Any

from .utils.devices import held_ports, release_held_devices

logger = logging.getLogger(__name__)

SO101_MOTORS: dict[int, tuple[str, str]] = {
    1: ("shoulder_pan", "base"),
    2: ("shoulder_lift", "shoulder"),
    3: ("elbow_flex", "elbow"),
    4: ("wrist_flex", "wrist"),
    5: ("wrist_roll", "wrist roll"),
    6: ("gripper", "gripper"),
}
PING_RETRIES = 2
RESET_WAIT_S = 3.0
RESET_MESSAGE = "Stopped by Reset hardware connection."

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


def _error_chain_text(exc: BaseException) -> str:
    parts: list[str] = []
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        parts.append(f"{type(current).__name__}: {current}")
        current = current.__cause__ or current.__context__
    return "\n".join(parts)


def _motor_phrase(ids: list[int]) -> str:
    names = [f"{SO101_MOTORS.get(i, (str(i), f'motor {i}'))[1]} motor (ID {i})" for i in ids]
    if len(names) == 1:
        return names[0]
    return ", ".join(names[:-1]) + " and " + names[-1]


def missing_motor_message(label: str, missing: list[int]) -> str:
    if len(missing) >= len(SO101_MOTORS):
        return (
            f"None of the {label}'s motors answered. Check that its power supply is plugged in and "
            "switched on, and that the cable from the USB board to the first motor is pushed in."
        )
    return (
        f"The {label}'s {_motor_phrase(missing)} did not answer. Check the cable into that motor and the one "
        "before it, and that the arm's power is on."
    )


def port_busy_message(port: str, label: str) -> str:
    owner = held_ports().get(port)
    if owner:
        return (
            f"{port} ({label}) is still held by Magnus Lab's {owner}. Stop it, or click "
            "Reset hardware connection on the home page."
        )
    return (
        f"{port} ({label}) is being used by another program. Close other robot programs and other "
        "Magnus Lab windows, or unplug the arm's USB cable and plug it back in."
    )


def port_missing_message(port: str, label: str) -> str:
    return (
        f"{port} ({label}) was not found. Plug in the arm's USB cable. If it is plugged in, the "
        "computer may have given it a new port: open Configure and pick the port again."
    )


def describe_hardware_error(exc: BaseException, label: str, port: str | None = None) -> str:
    """Say in plain words why an arm could not be used, then the original error."""
    detail = _error_chain_text(exc)
    lowered = detail.lower()
    where = port or "its USB port"
    if "missing motor ids" in lowered or "motor check failed" in lowered:
        ids = sorted({int(n) for n in _ids_after(lowered, "missing motor ids")})
        if ids:
            return f"{missing_motor_message(label, ids)}\n\n{exc}"
        return f"A motor on the {label} did not answer. Check its cables and power.\n\n{exc}"
    if any(marker in lowered for marker in _BUSY_MARKERS):
        return f"{port_busy_message(where, label)}\n\n{exc}"
    if any(marker in lowered for marker in _MISSING_MARKERS):
        return f"{port_missing_message(where, label)}\n\n{exc}"
    return f"The {label} on {where} could not be used: {str(exc).strip() or type(exc).__name__}"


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


def check_arm(port: str | None, label: str) -> dict[str, Any]:
    """Port exists, port is free, all six motors answer. Never leaves the port open."""
    result: dict[str, Any] = {"label": label, "port": port or "", "ok": False, "missing": [], "message": ""}
    if not port:
        result["message"] = f"No USB port is chosen for the {label}. Open Configure and pick its port."
        return result
    known = _list_ports()
    if known and port not in known:
        result["message"] = port_missing_message(port, label)
        return result
    if port in held_ports():
        result["message"] = port_busy_message(port, label)
        result["busy"] = True
        return result
    bus = None
    try:
        bus = _open_bus(port)
        bus.connect(handshake=False)
    except Exception as exc:
        result["message"] = describe_hardware_error(exc, label, port).split("\n\n", 1)[0]
        _close_bus(bus)
        return result
    try:
        missing = [i for i in SO101_MOTORS if bus.ping(i, num_retry=PING_RETRIES) is None]
    except Exception as exc:
        result["message"] = describe_hardware_error(exc, label, port).split("\n\n", 1)[0]
        return result
    finally:
        _close_bus(bus)
    result["missing"] = missing
    if missing:
        result["message"] = missing_motor_message(label, missing)
        return result
    result["ok"] = True
    result["message"] = f"All 6 motors answered on {port}."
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


def handle_hardware_check(leader_port: str | None, follower_port: str | None) -> dict[str, Any]:
    from . import record

    record.release_if_stuck()
    sessions = _sessions()
    arms = []
    for port, label in ((follower_port, "follower arm"), (leader_port, "leader arm")):
        if port is None:
            continue
        arms.append(check_arm(port, label))
    return {
        "torch": _torch_status(),
        "hf": _hf_status(),
        "arms": arms,
        "ports": _list_ports(),
        "sessions": sessions,
        "held_ports": held_ports(),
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
        message = f"Freed {', '.join(sorted(set(freed)))}. You can start again."
    elif stopped:
        message = "Stopped. You can start again."
    else:
        message = "Nothing was holding the arms. If an arm still won't connect, unplug its USB cable and plug it back in."
    return {"success": True, "stopped": stopped, "freed_ports": sorted(set(freed)), "message": message}
