"""Device cleanup helpers for LeRobot hardware wrappers.

Serial ports are a trust boundary on Windows: if a normal disconnect fails
while disabling torque, the COM handle can stay open until the Python process
exits. These helpers preserve LeRobot's normal disconnect behavior, then force
close the underlying port/cameras as a last resort.
"""

from __future__ import annotations

import logging
import threading
from contextlib import suppress
from typing import Any

_held: dict[int, tuple[Any, str]] = {}
_held_lock = threading.Lock()


def hold_device(device: Any, owner: str) -> None:
    """Remember an open device so Reset hardware connection can free it."""
    if device is None:
        return
    with _held_lock:
        _held[id(device)] = (device, owner)


def held_ports() -> dict[str, str]:
    """Serial ports Magnus Lab itself holds right now, mapped to what holds them."""
    with _held_lock:
        devices = list(_held.values())
    ports: dict[str, str] = {}
    for device, owner in devices:
        port = getattr(getattr(device, "bus", None), "port", None)
        if port:
            ports[str(port)] = owner
    return ports


def release_held_devices(logger: logging.Logger, owner: str | None = None) -> list[str]:
    """Force-close every held device (or only `owner`'s); returns the ports freed."""
    with _held_lock:
        chosen = [(key, dev) for key, (dev, who) in _held.items() if owner is None or who == owner]
        for key, _ in chosen:
            _held.pop(key, None)
    freed: list[str] = []
    for _, device in chosen:
        _force_close_device_resources(device, logger)
        port = getattr(getattr(device, "bus", None), "port", None)
        if port:
            freed.append(str(port))
    return freed


def safe_disconnect_device(device: Any, logger: logging.Logger, context: str = "cleanup") -> None:
    """Disconnect a LeRobot device and force-release resources on failure."""
    if device is None:
        return
    with _held_lock:
        _held.pop(id(device), None)

    try:
        device.disconnect()
        return
    except Exception as exc:
        logger.warning("Error disconnecting device during %s: %s", context, exc)

    _force_close_device_resources(device, logger)


def _force_close_device_resources(device: Any, logger: logging.Logger) -> None:
    """Best-effort release for serial/camera resources after disconnect fails."""
    bus = getattr(device, "bus", None)
    port_handler = getattr(bus, "port_handler", None)
    if port_handler is not None:
        with suppress(Exception):
            port_handler.clearPort()
        with suppress(Exception):
            port_handler.is_using = False
        try:
            port_handler.closePort()
            logger.info("Force-closed serial port after disconnect failure")
        except Exception as exc:
            logger.warning("Failed to force-close serial port after disconnect failure: %s", exc)

    cameras = getattr(device, "cameras", None)
    if isinstance(cameras, dict):
        for cam in cameras.values():
            try:
                cam.disconnect()
            except Exception as exc:
                logger.warning("Failed to disconnect camera after device cleanup failure: %s", exc)
