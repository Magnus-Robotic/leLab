import os
import uuid
from pathlib import Path

WINDOWS_MAX_PATH = 260
SHORT_CACHE_NAME = "lelab-hf"


def _is_windows() -> bool:
    return os.name == "nt"


def _windows_cache_candidates() -> list[Path]:
    override = os.environ.get("LELAB_HF_CACHE")
    drive = os.environ.get("SYSTEMDRIVE", "C:")
    candidates = [Path(override)] if override else []
    candidates += [Path(drive + os.sep) / SHORT_CACHE_NAME, Path.home() / f".{SHORT_CACHE_NAME}"]
    return candidates


def _writable(directory: Path) -> bool:
    try:
        directory.mkdir(parents=True, exist_ok=True)
        probe = directory / f".write-test-{uuid.uuid4().hex[:8]}"
        probe.write_bytes(b"")
        probe.unlink()
        return True
    except OSError:
        return False


def hub_cache_dir() -> str | None:
    """Where Hugging Face downloads go. None keeps huggingface_hub's own default.

    Windows refuses paths over 260 characters unless long paths are switched on,
    and the default cache under the user profile plus a model repo's snapshot
    layout goes past that, so Windows gets a short folder at the drive root."""
    if not _is_windows():
        return None
    for candidate in _windows_cache_candidates():
        if _writable(candidate):
            return str(candidate)
    return None


def path_too_long_message(exc: BaseException) -> str | None:
    """A plain explanation when a download failed because a Windows path was too long."""
    if not _is_windows() or not isinstance(exc, OSError):
        return None
    filename = getattr(exc, "filename", None) or ""
    if len(str(filename)) < WINDOWS_MAX_PATH - 20:
        return None
    return (
        "The model's files could not be saved: the folder path is longer than Windows allows "
        f"({len(str(filename))} characters, the limit is {WINDOWS_MAX_PATH}). "
        "Set LELAB_HF_CACHE to a short folder such as C:\\lelab-hf, or turn on Windows long paths."
    )
