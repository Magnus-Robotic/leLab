"""The Colab driver on a Windows laptop: UTF-8 output, no secrets in errors, GPU freed when start fails."""

from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from lelab.runners import colab_driver


def test_the_hugging_face_key_never_appears_in_an_error():
    shown = colab_driver.redact(["exec", "-s", "s1", "--env", "HF_TOKEN=hf_secret123"])
    assert "hf_secret123" not in shown
    assert shown.endswith("HF_TOKEN=***")


def test_colab_output_is_read_as_utf8_whatever_windows_defaults_to(monkeypatch):
    seen = {}

    def run(cmd, **kwargs):
        seen.update(kwargs)
        return subprocess.CompletedProcess(cmd, 0, stdout="⠐ working", stderr="")

    monkeypatch.setattr(colab_driver.shutil, "which", lambda _: "colab")
    monkeypatch.setattr(colab_driver.subprocess, "run", run)
    colab_driver.colab("sessions")
    assert seen["encoding"] == "utf-8" and seen["errors"] == "replace"
    assert seen["env"]["PYTHONUTF8"] == "1"


def test_a_failed_start_shows_the_gpu_log_hides_the_key_and_frees_the_gpu(monkeypatch, tmp_path: Path):
    calls: list[tuple[str, ...]] = []

    def colab(*args, check=True, timeout=0.0):
        calls.append(args)
        if args[0] == "exec":
            raise RuntimeError(f"`colab {colab_driver.redact(args)}` failed (1): ")
        if args[0] == "download":
            Path(args[4]).write_text(
                "+ installing lerobot\nERROR: No matching distribution\n", encoding="utf-8"
            )
        return SimpleNamespace(returncode=0, stdout="")

    lines: list[str] = []
    monkeypatch.setattr(colab_driver, "colab", colab)
    monkeypatch.setattr(colab_driver, "emit", lines.append)
    with pytest.raises(RuntimeError) as err:
        colab_driver.start_training("s1", "T4", "[]", tmp_path, "hf_secret123")
    assert "hf_secret123" not in str(err.value)
    assert "ERROR: No matching distribution" in lines
    assert ("stop", "-s", "s1") in calls


def test_the_colab_error_panel_becomes_one_readable_line_without_the_key(monkeypatch):
    panel = (
        "╭─────── Error ───────╮\n"
        "│ Session lelab-x is  │\n"
        "│ not connected; run  │\n"
        "│ colab auth login.   │\n"
        "│ token hf_secret123  │\n"
        "╰─────────────────────╯\n"
    )

    def run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr=panel)

    monkeypatch.setattr(colab_driver.shutil, "which", lambda _: "colab")
    monkeypatch.setattr(colab_driver.subprocess, "run", run)
    with pytest.raises(RuntimeError) as err:
        colab_driver.colab("exec", "-s", "s1", "--env", "HF_TOKEN=hf_secret123")
    message = str(err.value)
    assert "Session lelab-x is not connected; run colab auth login." in message
    assert "hf_secret123" not in message
    assert not set(message) & colab_driver.BOX_DRAWING


def test_exec_runs_the_training_script_from_this_computer(monkeypatch, tmp_path: Path):
    """`colab exec -f` opens the file locally; a /content path only exists on the GPU."""
    calls: list[tuple[str, ...]] = []

    def colab(*args, check=True, timeout=0.0):
        calls.append(args)
        return SimpleNamespace(returncode=0, stdout="started pid=1")

    monkeypatch.setattr(colab_driver, "colab", colab)
    monkeypatch.setattr(colab_driver, "emit", lambda _line: None)
    colab_driver.start_training("s1", "T4", "[]", tmp_path, "")
    exec_call = next(c for c in calls if c[0] == "exec")
    script = exec_call[exec_call.index("-f") + 1]
    assert Path(script).is_file()
    assert Path(script).name == "colab_vm_train.py"


def test_the_training_script_reads_the_same_on_any_windows_encoding():
    assert all(b < 128 for b in colab_driver.LOCAL_VM_SCRIPT.read_bytes())
