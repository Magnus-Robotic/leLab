"""Local orchestrator for a Google Colab training run.

Spawned as a subprocess by ColabCliJobRunner, exactly as the HF cloud runner
spawns `lerobot-train --job.target=...`: one local process whose stdout carries
the remote training log, so the existing SubprocessJobRunner pump, the metrics
parser and the Jobs UI all work unchanged.

It drives the `colab` CLI through the sequence the spike proved:

    colab new -s <session> --gpu T4      allocate a free-tier GPU
    colab upload ...                     push the training argv
    colab exec -f <local script>         run colab_vm_train.py (read from this
                                         computer) on the GPU: start training
                                         DETACHED, return at once
    colab download /content/train.log    poll progress over the Contents API
    colab download <checkpoints>.tgz     collect the trained policy
    colab stop -s <session>              release the GPU

Polling is done with `colab download` rather than `colab exec` on purpose: the
spike found exec's websocket can drop with "Connection was lost" mid-run, while
the Contents API keeps working.

Nothing here is interactive, and the user never sees any of it — the Training
page button is the only interface.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

POLL_INTERVAL_S = 15.0
# `colab exec`/`run` default to a 30s no-output idle timeout, which a quiet
# pip install or a slow first training step trips. 0 disables it.
NO_TIMEOUT = ["--timeout", "0"]

VM_LOG = "/content/train.log"
VM_DONE = "/content/train.done"
VM_ARGV = "/content/train_argv.json"
LOCAL_VM_SCRIPT = Path(__file__).with_name("colab_vm_train.py")
VM_TGZ = "/tmp/colab-policy.tgz"


def emit(msg: str) -> None:
    """One line to stdout — the runner's log pump reads these."""
    print(msg, flush=True)


def redact(args: tuple[str, ...] | list[str]) -> str:
    """The command as text, with every secret passed through --env hidden."""
    shown = []
    for arg in args:
        name, sep, _ = arg.partition("=")
        shown.append(f"{name}=***" if sep and ("TOKEN" in name or "KEY" in name) else arg)
    return " ".join(shown)


BOX_DRAWING = {chr(c) for c in range(0x2500, 0x2580)}


def readable(text: str, secrets: list[str]) -> str:
    """The Colab CLI's error panel as one plain line: no box borders, no secrets."""
    for secret in secrets:
        if secret:
            text = text.replace(secret, "***")
    words = "".join(" " if ch in BOX_DRAWING else ch for ch in text).split()
    return " ".join(words)


def _secret_values(args: tuple[str, ...]) -> list[str]:
    values = []
    for arg in args:
        name, sep, value = arg.partition("=")
        if sep and ("TOKEN" in name or "KEY" in name):
            values.append(value)
    return values


def colab(*args: str, check: bool = True, timeout: float = 900.0) -> subprocess.CompletedProcess:
    binary = shutil.which("colab")
    if binary is None:
        raise RuntimeError("the Google Colab CLI is not installed (`uv tool install google-colab-cli`)")
    proc = subprocess.run(
        [binary, *args],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        stdin=subprocess.DEVNULL,
        env={
            **os.environ,
            "OAUTHLIB_RELAX_TOKEN_SCOPE": "1",
            "PYTHONUTF8": "1",
            "PYTHONIOENCODING": "utf-8",
            "COLUMNS": "200",
            "NO_COLOR": "1",
        },
    )
    if check and proc.returncode != 0:
        detail = readable(f"{proc.stderr or ''} {proc.stdout or ''}", _secret_values(args))
        raise RuntimeError(f"`colab {redact(args)}` failed ({proc.returncode}): {detail[:3000]}")
    return proc


def show_remote_log_tail(session: str, out_dir: Path, lines: int = 40) -> None:
    """What the Colab GPU said before it failed, so the job log shows the real reason."""
    local_log = out_dir / "remote-train.log"
    got = colab("download", "-s", session, VM_LOG, str(local_log), check=False, timeout=300)
    if got.returncode != 0 or not local_log.exists():
        return
    tail = local_log.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:]
    if tail:
        emit("[colab] last lines from the Colab GPU:")
        for line in tail:
            emit(line)


def start_training(session: str, gpu: str, argv_json: str, out_dir: Path, token: str) -> None:
    emit(f"[colab] requesting a free {gpu} GPU...")
    colab("new", "-s", session, "--gpu", gpu, timeout=600)
    emit(f"COLAB_SESSION: {session}")
    emit("[colab] GPU session ready.")
    try:
        argv_path = out_dir / "train_argv.json"
        argv_path.write_text(argv_json)
        colab("upload", "-s", session, str(argv_path), VM_ARGV)
        emit("[colab] training script uploaded.")

        exec_args = ["exec", "-s", session, "-f", str(LOCAL_VM_SCRIPT), *NO_TIMEOUT]
        if token:
            exec_args += ["--env", f"HF_TOKEN={token}"]
        started = colab(*exec_args, timeout=900)
        for line in (started.stdout or "").splitlines():
            if line.strip():
                emit(line.rstrip())
    except Exception:
        show_remote_log_tail(session, out_dir)
        emit("[colab] training did not start; releasing the GPU...")
        colab("stop", "-s", session, check=False, timeout=300)
        raise
    emit("[colab] training started on the GPU. This machine can now be closed.")


GONE_AFTER_MISSES = 3
GPU_RECLAIMED_EXIT = 75
COLLECT_SCRIPT = """\
import pathlib
import tarfile

root = pathlib.Path("/content/outputs/train/run/checkpoints")
steps = sorted((p for p in root.iterdir() if p.name.isdigit()), key=lambda p: int(p.name)) if root.is_dir() else []
with tarfile.open("__TGZ__", "w:gz") as archive:
    for step in steps[-1:]:
        archive.add(step / "pretrained_model", arcname=f"outputs/train/run/checkpoints/{step.name}/pretrained_model")
print(f"packed {len(steps[-1:])} checkpoint")
""".replace("__TGZ__", VM_TGZ)


def poll(*args: str, timeout: float) -> subprocess.CompletedProcess | None:
    """One Colab CLI call where slowness costs a poll, not the run: a timeout is None."""
    try:
        return colab(*args, check=False, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None


def next_misses(misses: int, sessions: subprocess.CompletedProcess | None, session: str) -> int:
    """Count polls in a row where Colab answered and the session was not in its list.
    A failed or slow `colab sessions` says nothing, so it leaves the count alone."""
    if sessions is None or sessions.returncode != 0:
        return misses
    return misses + 1 if session not in (sessions.stdout or "") else 0


def training_exit_code(done_text: str) -> int:
    """train.done holds the trainer's exit code; runs started before that held 'finished'."""
    text = done_text.strip()
    if text == "finished":
        return 0
    try:
        return int(text)
    except ValueError:
        return 1


def model_repo(argv_json: str) -> str:
    try:
        argv = json.loads(argv_json)
    except ValueError:
        return ""
    if "--policy.repo_id" in argv:
        index = argv.index("--policy.repo_id")
        if index + 1 < len(argv):
            return str(argv[index + 1])
    return ""


def collect_latest_checkpoint(session: str, out_dir: Path) -> None:
    emit("[colab] collecting the trained policy...")
    script = out_dir / "collect_checkpoint.py"
    script.write_text(COLLECT_SCRIPT, encoding="utf-8")
    packed = poll("exec", "-s", session, "-f", str(script), *NO_TIMEOUT, timeout=900)
    if packed is None or packed.returncode != 0:
        emit("[colab] WARNING: could not pack the trained policy on the GPU.")
        return
    tgz = out_dir / "policy.tgz"
    got = poll("download", "-s", session, VM_TGZ, str(tgz), timeout=1800)
    if got is None or got.returncode != 0 or not tgz.exists():
        emit("[colab] WARNING: the policy archive could not be downloaded.")
        return
    try:
        with tarfile.open(tgz) as tf:
            tf.extractall(out_dir, filter="data")
        emit(f"[colab] trained policy downloaded to {out_dir}")
    except Exception as exc:
        emit(f"[colab] could not unpack the policy archive: {exc}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    ap.add_argument("--gpu", default="T4")
    ap.add_argument("--argv-json", required=True, help="training argv as a JSON list")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--reattach", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN", "")
    repo = model_repo(args.argv_json)

    if not args.reattach:
        start_training(args.session, args.gpu, args.argv_json, out_dir, token)
    else:
        emit(f"[colab] re-attached to session {args.session}.")

    sent = 0
    misses = 0
    reclaimed = False
    exit_code: int | None = None
    local_log = out_dir / "remote-train.log"
    done_marker = out_dir / "train.done"
    try:
        while True:
            time.sleep(POLL_INTERVAL_S)
            got = poll("download", "-s", args.session, VM_LOG, str(local_log), timeout=300)
            if got is not None and got.returncode == 0 and local_log.exists():
                lines = local_log.read_text(encoding="utf-8", errors="replace").splitlines()
                for line in lines[sent:]:
                    emit(line)
                sent = max(sent, len(lines))

            done_marker.unlink(missing_ok=True)
            probe = poll("download", "-s", args.session, VM_DONE, str(done_marker), timeout=120)
            if probe is not None and probe.returncode == 0 and done_marker.exists():
                exit_code = training_exit_code(done_marker.read_text(encoding="utf-8", errors="replace"))
                break

            sessions = poll("sessions", timeout=120)
            if sessions is None or sessions.returncode != 0:
                emit("[colab] could not reach Colab just now; checking again.")
            misses = next_misses(misses, sessions, args.session)
            if misses >= GONE_AFTER_MISSES:
                reclaimed = True
                emit("[colab] Colab took the free GPU back before training finished.")
                if repo:
                    emit(f"[colab] checkpoints saved so far are on Hugging Face: {repo}")
                break

        if exit_code is not None:
            collect_latest_checkpoint(args.session, out_dir)
    finally:
        emit("[colab] releasing the GPU...")
        poll("stop", "-s", args.session, timeout=300)
        emit("[colab] GPU released. Nothing is still running or being charged.")

    if exit_code == 0:
        emit("[colab] training finished.")
        return 0
    if reclaimed:
        return GPU_RECLAIMED_EXIT
    if exit_code is not None:
        emit(f"[colab] training stopped with an error (exit code {exit_code}); see the log above.")
    return 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # surfaced in the job log the UI shows
        emit(f"[colab] ERROR: {exc}")
        raise SystemExit(1)
