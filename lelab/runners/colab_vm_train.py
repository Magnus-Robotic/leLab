"""Runs ON the Colab VM, not on the user's machine.

Uploaded by colab_driver.py and executed once through `colab exec`. It starts
`lerobot-train` as a DETACHED process (its own process group) and returns
immediately, so the local client can disconnect — closing the laptop must not
kill training. Progress is appended to /content/train.log, which the driver
polls over the Contents API.

Reads the training argv from /content/train_argv.json and the Hugging Face
token from the environment (`colab exec --env HF_TOKEN=...`). The token is
never written to disk here and never printed.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

CONTENT = Path("/content")
LOG = CONTENT / "train.log"
DONE = CONTENT / "train.done"
FAILED = CONTENT / "train.failed"
PID = CONTENT / "train.pid"


def main() -> int:
    argv = json.loads((CONTENT / "train_argv.json").read_text())
    token = os.environ.get("HF_TOKEN", "")

    for stale in (DONE, FAILED, PID):
        stale.unlink(missing_ok=True)

    env = dict(os.environ)
    if token:
        # lerobot and huggingface_hub both read HF_TOKEN; passing it through the
        # environment is what removes the interactive `hf auth login` the old
        # notebook walkthrough required.
        env["HF_TOKEN"] = token
    env["PYTHONUNBUFFERED"] = "1"

    LOG.write_text("")
    log = LOG.open("a", buffering=1)
    log.write(f"hugging face token supplied: {bool(token)}\n")

    # A fresh Colab runtime has no lerobot. Install it before training; the
    # [dataset] extra pulls the av codecs episode decoding needs. ([train] does
    # not exist in 0.7 — asking for it fails the install outright.)
    log.write("+ installing lerobot on the Colab GPU (about a minute)\n")
    log.flush()
    install = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "lerobot[dataset]"],
        stdout=log,
        stderr=subprocess.STDOUT,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )
    if install.returncode != 0:
        log.write("installing lerobot failed; see the output above\n")
        FAILED.write_text("pip install lerobot failed")
        return 1
    log.write("+ lerobot installed\n")

    log.write("+ " + " ".join(argv) + "\n")

    # start_new_session detaches the child into its own process group, so it
    # survives this exec returning AND the local client going away.
    proc = subprocess.Popen(
        argv,
        stdout=log,
        stderr=subprocess.STDOUT,
        env=env,
        cwd=str(CONTENT),
        start_new_session=True,
    )
    PID.write_text(str(proc.pid))

    # A tiny watcher marks completion so the driver can stop polling without
    # needing a live kernel connection.
    watcher = (
        "import subprocess,sys,pathlib;"
        f"rc=subprocess.Popen(['/bin/sh','-c','while kill -0 {proc.pid} 2>/dev/null; do sleep 2; done']).wait();"
        f"p=pathlib.Path('{DONE}');"
        f"p.write_text('finished')"
    )
    subprocess.Popen([sys.executable, "-c", watcher], start_new_session=True)

    print(f"started pid={proc.pid} log={LOG}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
