"""Local orchestrator for a Google Colab training run.

Spawned as a subprocess by ColabCliJobRunner, exactly as the HF cloud runner
spawns `lerobot-train --job.target=...`: one local process whose stdout carries
the remote training log, so the existing SubprocessJobRunner pump, the metrics
parser and the Jobs UI all work unchanged.

It drives the `colab` CLI through the sequence the spike proved:

    colab new -s <session> --gpu T4      allocate a free-tier GPU
    colab upload ...                     push the VM-side script + argv
    colab exec -f colab_vm_train.py      start training DETACHED, return at once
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
VM_SCRIPT = "/content/colab_vm_train.py"
VM_TGZ = "/tmp/colab-policy.tgz"


def emit(msg: str) -> None:
    """One line to stdout — the runner's log pump reads these."""
    print(msg, flush=True)


def colab(*args: str, check: bool = True, timeout: float = 900.0) -> subprocess.CompletedProcess:
    binary = shutil.which("colab")
    if binary is None:
        raise RuntimeError("the Google Colab CLI is not installed (`uv tool install google-colab-cli`)")
    proc = subprocess.run(
        [binary, *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        stdin=subprocess.DEVNULL,
        env={**os.environ, "OAUTHLIB_RELAX_TOKEN_SCOPE": "1"},
    )
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"`colab {' '.join(args)}` failed ({proc.returncode}): "
            f"{(proc.stderr or proc.stdout or '').strip()[:400]}"
        )
    return proc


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

    if not args.reattach:
        emit(f"[colab] requesting a free {args.gpu} GPU...")
        colab("new", "-s", args.session, "--gpu", args.gpu, timeout=600)
        # The marker ColabCliJobRunner scrapes to persist the session name.
        emit(f"COLAB_SESSION: {args.session}")
        emit("[colab] GPU session ready.")

        here = Path(__file__).parent
        argv_path = out_dir / "train_argv.json"
        argv_path.write_text(args.argv_json)
        colab("upload", "-s", args.session, str(here / "colab_vm_train.py"), VM_SCRIPT)
        colab("upload", "-s", args.session, str(argv_path), VM_ARGV)
        emit("[colab] training script uploaded.")

        exec_args = ["exec", "-s", args.session, "-f", VM_SCRIPT, *NO_TIMEOUT]
        if token:
            # Injected into the VM process only; never logged, never on disk.
            exec_args += ["--env", f"HF_TOKEN={token}"]
        started = colab(*exec_args, timeout=900)
        for line in (started.stdout or "").splitlines():
            if line.strip():
                emit(line.rstrip())
        emit("[colab] training started on the GPU. This machine can now be closed.")
    else:
        emit(f"[colab] re-attached to session {args.session}.")

    sent = 0
    finished = False
    while True:
        time.sleep(POLL_INTERVAL_S)
        local_log = out_dir / "remote-train.log"
        got = colab("download", "-s", args.session, VM_LOG, str(local_log), check=False, timeout=300)
        if got.returncode == 0 and local_log.exists():
            lines = local_log.read_text(errors="replace").splitlines()
            for line in lines[sent:]:
                emit(line)
            sent = max(sent, len(lines))

        done_marker = out_dir / "train.done"
        probe = colab("download", "-s", args.session, VM_DONE, str(done_marker), check=False, timeout=120)
        if probe.returncode == 0 and done_marker.exists():
            finished = True
            break

        alive = colab("sessions", check=False, timeout=120)
        if args.session not in (alive.stdout or ""):
            emit("[colab] the GPU session is gone; stopping.")
            break

    if finished:
        emit("[colab] training finished; collecting the trained policy...")
        pack = (
            "import tarfile,pathlib;"
            "root=pathlib.Path('/content/outputs');"
            f"t=tarfile.open('{VM_TGZ}','w:gz');"
            "t.add(root, arcname='outputs') if root.exists() else None;"
            "t.close();"
            f"print('packed {VM_TGZ}')"
        )
        colab("exec", "-s", args.session, "-c", pack, *NO_TIMEOUT, check=False, timeout=900)
        tgz = out_dir / "policy.tgz"
        got = colab("download", "-s", args.session, VM_TGZ, str(tgz), check=False, timeout=1800)
        if got.returncode == 0 and tgz.exists():
            try:
                with tarfile.open(tgz) as tf:
                    tf.extractall(out_dir, filter="data")
                emit(f"[colab] trained policy downloaded to {out_dir}")
            except Exception as exc:
                emit(f"[colab] could not unpack the policy archive: {exc}")
        else:
            emit("[colab] WARNING: the policy archive could not be downloaded.")

    emit("[colab] releasing the GPU...")
    colab("stop", "-s", args.session, check=False, timeout=300)
    emit("[colab] GPU released. Nothing is still running or being charged.")
    return 0 if finished else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # surfaced in the job log the UI shows
        emit(f"[colab] ERROR: {exc}")
        raise SystemExit(1)
