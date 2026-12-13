"""Find SO-ARM arms by their USB adapter, so nobody ever has to know a port.

Windows renumbers COM ports on replug, socket change and reboot, so a stored
port goes stale on its own. Each arm is remembered by its adapter's USB serial
number (or, for clone adapters without a usable serial, the physical USB socket
path); the port in the robot record is only a cache, refreshed on every read.
"""

from __future__ import annotations

import hashlib
import logging
import threading
import time
from collections import Counter
from contextlib import suppress
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

from .utils import config
from .utils.devices import held_ports, hold_device, release_held_devices

logger = logging.getLogger(__name__)

ADAPTER_VIDS = {0x1A86: "CH340/CH343", 0x0403: "FTDI", 0x10C4: "CP210x"}
ROLES = ("leader", "follower")
ROLE_LABEL = {"leader": "leader arm", "follower": "follower arm"}
IDENTITY_PARTS = ("serial", "usb_location", "vid_pid")
DETECTION_OWNER = "arm detection"

SAMPLE_INTERVAL_S = 0.05
MIN_MOTION_TICKS = 300
CLEAR_MARGIN = 3.0
STILL_FLOOR_TICKS = 40
AMBIGUOUS_AFTER_S = 8.0
GIVE_UP_AFTER_S = 120.0
FULL_TURN_TICKS = 4096

WIGGLE_PROMPT = {
    "leader": "Take hold of the arm you will be moving, and wiggle it.",
    "follower": "Now take hold of the robot arm (the one that copies your moves), and wiggle it.",
}
NO_ARMS_MESSAGE = "No arms are connected. Plug both arms' USB cables into this computer."
SETTLE_S = 1.0
AMBIGUOUS_PROMPT = (
    "We couldn't tell which arm moved. Keep the other arm still, and wiggle only the one you will be moving."
)


@dataclass(frozen=True)
class Adapter:
    port: str
    serial: str
    usb_location: str
    vid_pid: str

    @property
    def key(self) -> str:
        """An id for the browser that never reveals the port."""
        raw = f"{self.serial}|{self.usb_location}|{self.port}"
        return "arm-" + hashlib.sha1(raw.encode()).hexdigest()[:10]

    def identity(self, role: str) -> dict[str, str]:
        return {
            f"{role}_serial": self.serial,
            f"{role}_usb_location": self.usb_location,
            f"{role}_vid_pid": self.vid_pid,
        }


def _comports():
    from serial.tools import list_ports

    return list_ports.comports()


def list_adapters() -> list[Adapter]:
    """USB serial adapters of the kinds SO-ARM kits ship with. Phones, printers and the rest are ignored."""
    seen: dict[tuple[str, str], tuple[str, str, str, str]] = {}
    for p in _comports():
        if p.vid not in ADAPTER_VIDS:
            continue
        serial = (p.serial_number or "").strip()
        location = (p.location or "").strip()
        vid_pid = f"{p.vid:04X}:{(p.pid or 0):04X}"
        same_device = (serial, location) if (serial or location) else (p.device, "")
        current = seen.get(same_device)
        if current is None or (p.device.startswith("/dev/cu.") and not current[0].startswith("/dev/cu.")):
            seen[same_device] = (p.device, serial, location, vid_pid)
    shared = Counter(serial for _, serial, _, _ in seen.values() if serial)
    return [
        Adapter(
            port=port, serial=serial if shared[serial] == 1 else "", usb_location=location, vid_pid=vid_pid
        )
        for port, serial, location, vid_pid in sorted(seen.values())
    ]


def _stored_identity(record: dict, role: str) -> dict[str, str]:
    return {part: str(record.get(f"{role}_{part}") or "") for part in IDENTITY_PARTS}


def _has_identity(record: dict, role: str) -> bool:
    stored = _stored_identity(record, role)
    return bool(stored["serial"] or stored["usb_location"])


def _match(stored: dict[str, str], adapters: list[Adapter]) -> Adapter | None:
    if stored["serial"]:
        return next((a for a in adapters if a.serial == stored["serial"]), None)
    if stored["usb_location"]:
        return next(
            (
                a
                for a in adapters
                if a.usb_location == stored["usb_location"]
                and (not stored["vid_pid"] or a.vid_pid == stored["vid_pid"])
            ),
            None,
        )
    return None


def resolve(record: dict, adapters: list[Adapter]) -> tuple[dict[str, Adapter | None], dict[str, str]]:
    """Which adapter each role is today, and the record fields that need refreshing.

    A record from before this change has a port and no identity: if that port is
    present now, it silently gains the identity of the adapter on it.
    """
    resolved: dict[str, Adapter | None] = {}
    claimed: set[str] = set()
    for role in ROLES:
        found = _match(_stored_identity(record, role), adapters)
        if found is not None and found.key not in claimed:
            resolved[role] = found
            claimed.add(found.key)
        else:
            resolved[role] = None
    for role in ROLES:
        if resolved[role] is not None or _has_identity(record, role):
            continue
        cached = record.get(f"{role}_port") or ""
        found = next((a for a in adapters if cached and a.port == cached and a.key not in claimed), None)
        if found is not None:
            resolved[role] = found
            claimed.add(found.key)
    updates: dict[str, str] = {}
    for role, found in resolved.items():
        if found is None:
            continue
        wanted = {**found.identity(role), f"{role}_port": found.port}
        updates.update({k: v for k, v in wanted.items() if record.get(k) != v})
    return resolved, updates


def resolve_robot(name: str, adapters: list[Adapter] | None = None) -> dict | None:
    """The robot record with today's ports, saved back when they moved."""
    record = config.get_robot_record(name)
    if record is None:
        return None
    try:
        adapters = list_adapters() if adapters is None else adapters
    except Exception as exc:
        logger.warning("Could not list USB adapters: %s", exc)
        return record
    _, updates = resolve(record, adapters)
    if updates:
        config.save_robot_record(name, updates, allow_create=False)
        record.update(updates)
        logger.info(
            "Robot %s: arms found on today's ports %s",
            name,
            {k: v for k, v in updates.items() if k.endswith("_port")},
        )
    return record


def current_ports(name: str) -> dict[str, str] | None:
    """Each role's port today, or "" when that arm isn't plugged in. Never a stale cached port."""
    record = config.get_robot_record(name)
    if record is None:
        return None
    try:
        adapters = list_adapters()
    except Exception as exc:
        logger.warning("Could not list USB adapters: %s", exc)
        return {role: record.get(f"{role}_port") or "" for role in ROLES}
    resolved, updates = resolve(record, adapters)
    if updates:
        config.save_robot_record(name, updates, allow_create=False)
    ports = {role: (found.port if found else "") for role, found in resolved.items()}
    for role in ROLES:
        if ports[role] or _has_identity(record, role):
            continue
        cached = record.get(f"{role}_port") or ""
        if cached and cached in _all_ports():
            ports[role] = cached
    return ports


def _all_ports() -> list[str]:
    return [p.device for p in _comports()]


def resolve_all_robots() -> list[dict]:
    try:
        adapters = list_adapters()
    except Exception as exc:
        logger.warning("Could not list USB adapters: %s", exc)
        return config.list_robot_records()
    records = []
    for record in config.list_robot_records():
        resolved = resolve_robot(record["name"], adapters)
        records.append(resolved if resolved is not None else record)
    return records


@dataclass
class Probe:
    ids: list[int]
    busy: bool = False


OPEN_ATTEMPTS = 3
REOPEN_WAIT_S = 0.4


def responding_ids(bus) -> list[int]:
    """Motor ids that answer. Broadcast ping often misses motors on Windows, so each missing one is asked by name."""
    from .hardware import PING_RETRIES, SO101_MOTORS

    found: set[int] = set()
    with suppress(Exception):
        found.update(i for i in (bus.broadcast_ping(num_retry=PING_RETRIES) or {}) if i in SO101_MOTORS)
    for motor_id in SO101_MOTORS:
        if motor_id not in found:
            with suppress(Exception):
                if bus.ping(motor_id, num_retry=PING_RETRIES) is not None:
                    found.add(motor_id)
    return sorted(found)


def _connect_with_retries(port: str):
    """Windows can take a moment to let go of a port that was just closed."""
    from .hardware import _close_bus, _open_bus

    last: Exception | None = None
    for attempt in range(OPEN_ATTEMPTS):
        bus = None
        try:
            bus = _open_bus(port)
            bus.connect(handshake=False)
            return bus
        except Exception as exc:
            last = exc
            _close_bus(bus)
            if attempt + 1 < OPEN_ATTEMPTS:
                time.sleep(REOPEN_WAIT_S)
    raise last if last is not None else RuntimeError(f"Could not open {port}")


def probe(adapter: Adapter) -> Probe:
    """Which motor ids answer on this adapter. Silence means no arm, or an arm with its power off."""
    from .hardware import _close_bus

    if adapter.port in held_ports():
        return Probe(ids=[], busy=True)
    bus = None
    try:
        bus = _connect_with_retries(adapter.port)
        return Probe(ids=responding_ids(bus))
    except Exception as exc:
        text = str(exc).lower() + str(exc.__cause__ or "").lower()
        busy = any(m in text for m in ("access is denied", "permission", "busy", "being used"))
        logger.info("Probe of %s failed: %s", adapter.port, exc)
        return Probe(ids=[], busy=busy)
    finally:
        _close_bus(bus)


def _role_view(role: str, adapter: Adapter | None, message: str = "") -> dict[str, Any]:
    return {"role": role, "label": ROLE_LABEL[role], "connected": adapter is not None, "message": message}


def _busy_with_session() -> str | None:
    from . import record, teleoperate
    from .calibrate import calibration_manager

    if teleoperate.teleoperation_active:
        return "teleoperation"
    if record.recording_active:
        return "a recording"
    if calibration_manager.status.calibration_active:
        return "calibration"
    return None


def arm_status(name: str) -> dict[str, Any]:
    """Everything the setup screen needs, worded for a student. No ports."""
    from .hardware import CABLE_MESSAGE, not_responding_message, usb_devices_in_error

    record = config.get_robot_record(name)
    if record is None:
        return {"state": "error", "message": "This robot was deleted. Go back to the home page."}
    adapters = list_adapters()
    resolved, updates = resolve(record, adapters)
    note = ""
    if updates:
        config.save_robot_record(name, updates, allow_create=False)
        record.update(updates)
    missing = [role for role in ROLES if resolved[role] is None]
    if not missing:
        return {
            "state": "ready",
            "message": "Both arms are connected.",
            "roles": [_role_view(role, resolved[role]) for role in ROLES],
        }
    running = _busy_with_session()
    if running:
        return {
            "state": "busy",
            "message": f"Stop {running} first, then come back here.",
            "roles": [_role_view(role, resolved[role]) for role in ROLES],
        }
    claimed = {a.key for a in resolved.values() if a is not None}
    unclaimed = [a for a in adapters if a.key not in claimed]
    probes = {a.key: probe(a) for a in unclaimed}
    arms = [a for a in unclaimed if probes[a.key].ids]
    silent = [a for a in unclaimed if not probes[a.key].ids and not probes[a.key].busy]
    busy = [a for a in unclaimed if probes[a.key].busy]

    if len(missing) == 1:
        role = missing[0]
        if len(arms) == 1:
            new_arm = arms[0]
            replaced = _has_identity(record, role)
            fields = {**new_arm.identity(role), f"{role}_port": new_arm.port}
            config.save_robot_record(name, fields, allow_create=False)
            resolved[role] = new_arm
            note = (
                f"A new USB adapter was found. It is now the {ROLE_LABEL[role]}."
                if replaced
                else f"Found the {ROLE_LABEL[role]}."
            )
            return {
                "state": "ready",
                "message": "Both arms are connected.",
                "note": note,
                "roles": [_role_view(r, resolved[r]) for r in ROLES],
            }
        if len(arms) > 1:
            return {
                "state": "needs_wiggle",
                "message": WIGGLE_PROMPT[role],
                "wiggle_role": role,
                "roles": [_role_view(r, resolved[r]) for r in ROLES],
            }
        reason = _absent_reason(ROLE_LABEL[role], silent, busy)
        return {
            "state": "missing",
            "message": reason,
            "roles": [_role_view(r, resolved[r], reason if r == role else "") for r in ROLES],
        }

    if len(arms) >= 2:
        return {
            "state": "needs_wiggle",
            "message": WIGGLE_PROMPT["leader"],
            "wiggle_role": "leader",
            "roles": [_role_view(r, None) for r in ROLES],
        }
    if len(arms) == 1:
        return {
            "state": "one_arm",
            "message": "Only one arm is connected. Plug in the other, or carry on with this one.",
            "candidate": arms[0].key,
            "roles": [_role_view(r, None) for r in ROLES],
        }
    if len(silent) == 1:
        reason = not_responding_message("arm")
    elif silent:
        reason = (
            "The arms are connected but not responding. Check that their power supplies are plugged in and "
            "switched on."
        )
    elif busy:
        reason = "Another program is using the arms. Close other robot programs, then try again."
    elif usb_devices_in_error():
        reason = CABLE_MESSAGE
    else:
        reason = NO_ARMS_MESSAGE
    return {"state": "missing", "message": reason, "roles": [_role_view(r, None, reason) for r in ROLES]}


def _absent_reason(label: str, silent: list[Adapter], busy: list[Adapter]) -> str:
    from .hardware import not_connected_message, not_responding_message

    if silent:
        return not_responding_message(label)
    if busy:
        return f"Another program is using the {label}. Close other robot programs, then try again."
    return not_connected_message(label)


def assign(name: str, key: str, role: str) -> dict[str, Any]:
    """The one-arm case: the user says which arm this is."""
    if role not in ROLES:
        raise ValueError("Pick leader or follower.")
    found = next((a for a in list_adapters() if a.key == key), None)
    if found is None:
        raise LookupError("That arm is no longer connected. Plug it back in and try again.")
    other = "follower" if role == "leader" else "leader"
    record = config.get_robot_record(name) or {}
    fields = {**found.identity(role), f"{role}_port": found.port}
    if _match(_stored_identity(record, other), [found]) is not None:
        fields.update({f"{other}_{part}": "" for part in IDENTITY_PARTS})
    config.save_robot_record(name, fields, allow_create=False)
    return arm_status(name)


def swap(name: str) -> dict[str, Any]:
    """One click when the roles came out the wrong way round. Calibrations belong to the old roles, so they go."""
    record = config.get_robot_record(name)
    if record is None:
        raise LookupError("This robot was deleted.")
    fields: dict[str, str] = {}
    for part in (*IDENTITY_PARTS, "port"):
        fields[f"leader_{part}"] = str(record.get(f"follower_{part}") or "")
        fields[f"follower_{part}"] = str(record.get(f"leader_{part}") or "")
    had_calibration = bool(record.get("leader_config") or record.get("follower_config"))
    fields["leader_config"] = ""
    fields["follower_config"] = ""
    config.save_robot_record(name, fields, allow_create=False)
    status = arm_status(name)
    status["note"] = (
        "Swapped. Calibrate both arms again, because each calibration belonged to the other arm."
        if had_calibration
        else "Swapped leader and follower."
    )
    return status


class _Watch:
    """Raw joint positions on one adapter, unwrapped, so motion is the range each joint covered."""

    def __init__(self, adapter: Adapter, bus, names: list[str]):
        self.adapter = adapter
        self.bus = bus
        self.names = names
        self.last: dict[str, int] = {}
        self.pos: dict[str, float] = {}
        self.low: dict[str, float] = {}
        self.high: dict[str, float] = {}

    def reset(self) -> None:
        self.last, self.pos, self.low, self.high = {}, {}, {}, {}

    def sample(self) -> None:
        try:
            values = self.bus.sync_read("Present_Position", self.names, normalize=False)
        except Exception:
            values = {}
            for n in self.names:
                with suppress(Exception):
                    values[n] = self.bus.read("Present_Position", n, normalize=False)
        for n, raw in values.items():
            raw = int(raw)
            if n in self.last:
                step = raw - self.last[n]
                if step > FULL_TURN_TICKS // 2:
                    step -= FULL_TURN_TICKS
                elif step < -FULL_TURN_TICKS // 2:
                    step += FULL_TURN_TICKS
                self.pos[n] += step
            else:
                self.pos[n] = 0.0
            self.last[n] = raw
            self.low[n] = min(self.low.get(n, 0.0), self.pos[n])
            self.high[n] = max(self.high.get(n, 0.0), self.pos[n])

    @property
    def motion(self) -> float:
        return sum(self.high[n] - self.low[n] for n in self.high)


def pick_moved(motions: dict[str, float]) -> str | None:
    """The one adapter that clearly moved more than every other, or None when it isn't clear yet."""
    if not motions:
        return None
    ranked = sorted(motions.items(), key=lambda kv: kv[1], reverse=True)
    best_key, best = ranked[0]
    runner_up = ranked[1][1] if len(ranked) > 1 else 0.0
    if best < MIN_MOTION_TICKS:
        return None
    if best < CLEAR_MARGIN * max(runner_up, STILL_FLOOR_TICKS):
        return None
    return best_key


class IdentifySession:
    def __init__(self, robot_name: str, candidates: list[Adapter], roles: list[str]):
        self.robot_name = robot_name
        self.candidates = candidates
        self.roles = roles
        self.state = "starting"
        self.role = roles[0]
        self.message = WIGGLE_PROMPT[self.role]
        self.assigned: dict[str, Adapter] = {}
        self.ambiguous = False
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._run, name="arm-identify", daemon=True)

    def view(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "role": self.role,
            "message": self.message,
            "ambiguous": self.ambiguous,
            "assigned": sorted(self.assigned),
        }

    def cancel(self) -> None:
        self._stop.set()

    def _open(self) -> list[_Watch]:
        from .hardware import SO101_MOTORS, _close_bus

        watches = []
        for adapter in self.candidates:
            try:
                bus = _connect_with_retries(adapter.port)
            except Exception as exc:
                logger.warning("Could not open %s for the wiggle test: %s", adapter.port, exc)
                continue
            names = [SO101_MOTORS[i][0] for i in responding_ids(bus)]
            if not names:
                logger.warning("No motor answered on %s for the wiggle test", adapter.port)
                _close_bus(bus)
                continue
            hold_device(SimpleNamespace(bus=bus, cameras={}), DETECTION_OWNER)
            with suppress(Exception):
                bus.disable_torque(names)
            watches.append(_Watch(adapter, bus, names))
        settle_until = time.time() + SETTLE_S
        while time.time() < settle_until and not self._stop.is_set():
            for w in watches:
                w.sample()
            time.sleep(SAMPLE_INTERVAL_S)
        for w in watches:
            w.reset()
        return watches

    def _run(self) -> None:
        try:
            watches = self._open()
            if len(watches) < max(2, len(self.roles)):
                self.state = "failed"
                self.message = (
                    "One arm did not answer. Check that both arms' power supplies are plugged in "
                    "and both USB cables are in, then click Try again."
                )
                return
            self.state = "waiting"
            started = time.time()
            window_started = started
            while not self._stop.is_set():
                if time.time() - started > GIVE_UP_AFTER_S:
                    self.state = "failed"
                    self.message = "No arm moved. Click Try again when you are ready to wiggle the arm."
                    return
                open_watches = [
                    w for w in watches if w.adapter.key not in {a.key for a in self.assigned.values()}
                ]
                for w in open_watches:
                    w.sample()
                winner = pick_moved({w.adapter.key: w.motion for w in open_watches})
                if winner is not None:
                    self.assigned[self.role] = next(
                        w.adapter for w in open_watches if w.adapter.key == winner
                    )
                    remaining_roles = [r for r in self.roles if r not in self.assigned]
                    left = [w for w in open_watches if w.adapter.key != winner]
                    if remaining_roles and len(left) == 1:
                        self.assigned[remaining_roles[0]] = left[0].adapter
                        remaining_roles = []
                    if not remaining_roles:
                        self._save()
                        self.state = "done"
                        self.message = "Got it. Both arms are set up."
                        return
                    self.role = remaining_roles[0]
                    self.message = WIGGLE_PROMPT[self.role]
                    self.ambiguous = False
                    for w in left:
                        w.reset()
                    window_started = time.time()
                elif time.time() - window_started > AMBIGUOUS_AFTER_S:
                    if any(w.motion >= MIN_MOTION_TICKS for w in open_watches):
                        self.ambiguous = True
                        self.message = AMBIGUOUS_PROMPT
                    for w in open_watches:
                        w.reset()
                    window_started = time.time()
                time.sleep(SAMPLE_INTERVAL_S)
            self.state = "cancelled"
        except Exception as exc:
            logger.warning("Arm identification failed: %s", exc)
            self.state = "failed"
            self.message = "Could not read the arms. Check both arms' power and USB cables, then try again."
        finally:
            release_held_devices(logger, owner=DETECTION_OWNER)

    def _save(self) -> None:
        fields: dict[str, str] = {}
        for role, adapter in self.assigned.items():
            fields.update(adapter.identity(role))
            fields[f"{role}_port"] = adapter.port
        config.save_robot_record(self.robot_name, fields, allow_create=False)
        logger.info("Robot %s: roles set by wiggle test", self.robot_name)


_session: IdentifySession | None = None
_session_lock = threading.Lock()


def identify_active() -> bool:
    session = _session
    return session is not None and session.thread.is_alive()


def start_identify(name: str) -> dict[str, Any]:
    global _session
    cancel_identify()
    status = arm_status(name)
    if status["state"] != "needs_wiggle":
        return {"state": status["state"], "message": status.get("message", ""), "status": status}
    role = status["wiggle_role"]
    record = config.get_robot_record(name) or {}
    adapters = list_adapters()
    resolved, _ = resolve(record, adapters)
    claimed = {a.key for a in resolved.values() if a is not None}
    candidates = [a for a in adapters if a.key not in claimed and probe(a).ids]
    roles = [r for r in ROLES if resolved[r] is None]
    if role in roles:
        roles.remove(role)
        roles.insert(0, role)
    with _session_lock:
        if _session is not None and _session.thread.is_alive():
            _session.cancel()
            _session.thread.join(timeout=2)
        _session = IdentifySession(name, candidates, roles)
        _session.thread.start()
        return _session.view()


def identify_status() -> dict[str, Any]:
    session = _session
    if session is None:
        return {"state": "idle", "message": ""}
    return session.view()


def cancel_identify() -> dict[str, Any]:
    session = _session
    if session is not None:
        session.cancel()
        session.thread.join(timeout=2)
    return identify_status()
