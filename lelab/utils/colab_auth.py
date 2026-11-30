# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Google Colab sign-in for the UI, so nobody has to open a terminal.

`google-colab-cli`'s oauth2 flow binds no local port: it prints an
authorization URL and then blocks on `input()` waiting for the code the user
pastes back from the browser. That makes it drivable from a web UI — we spawn
an authenticated command under a pipe, scrape the URL, hand it to the frontend,
and feed the pasted code back to the same still-running process. The token
lands in the OS keyring (service `google-colab-cli`), so this happens once per
machine.

The command we drive is `colab usage`: the cheapest *supported* command that
needs credentials. Notably it is not `colab whoami`, which is a hidden
developer-only command that calls `creds.refresh()` unconditionally on every
run. Google rejects that refresh_token grant — it carries the scope list the
CLI hardcodes in `auth.PUBLIC_SCOPES` — with `invalid_scope: Bad Request`, so
`whoami` exits non-zero on a machine that is perfectly well signed in. Reading
sign-in off that exit code reported every successful sign-in as a failure.

Mirrors utils/hf_auth.py: a status getter the Training page polls and a
handler for the value the user pastes.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import threading
import time

logger = logging.getLogger(__name__)

PROBE_ARGS = ("usage",)
LOGIN_COMMAND = "colab usage"

# auth.py prints the consent URL on its own line before blocking on input().
_URL_RE = re.compile(r"(https://accounts\.google\.com/\S+)")
# `colab usage` prints the compute-unit balance, and only reaches that line
# after an authenticated RPC has come back.
_BALANCE_RE = re.compile(r"^Current balance:", re.M)

# oauthlib aborts when Google returns a scope string that differs from the one
# the CLI asked for, which the remote-consent flow routinely does.
_ENV = {"OAUTHLIB_RELAX_TOKEN_SCOPE": "1"}

_URL_WAIT_S = 45.0
_CODE_WAIT_S = 90.0
_PROBE_TIMEOUT_S = 25.0

# One parked login at a time. A second `colab` login would mint a second
# one-time code and invalidate the first — the exact failure the spike hit.
_lock = threading.Lock()
_pending: _PendingLogin | None = None


def colab_cli_path() -> str | None:
    """Absolute path to the `colab` binary, or None if it is not installed."""
    return shutil.which("colab")


def _probe_env() -> dict:
    return {**os.environ, **_ENV}


class _PendingLogin:
    """A `colab usage` process parked on its `Enter the authorization code:`
    prompt, holding the one-time code challenge the user's code is validated
    against."""

    def __init__(self) -> None:
        self.proc = subprocess.Popen(
            [colab_cli_path(), *PROBE_ARGS],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=_probe_env(),
        )
        self.url: str | None = None
        self.output: list[str] = []
        self.started_at = time.time()
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    def _read(self) -> None:
        for line in self.proc.stdout:  # type: ignore[union-attr]
            self.output.append(line.rstrip("\n"))
            if self.url is None:
                m = _URL_RE.search(line)
                if m:
                    self.url = m.group(1).rstrip(".,")

    def wait_for_url(self, timeout: float = _URL_WAIT_S) -> str | None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.url:
                return self.url
            if self.proc.poll() is not None:
                return None
            time.sleep(0.2)
        return None

    def tail(self) -> str:
        return "\n".join(self.output[-6:])

    def submit(self, code: str) -> tuple[bool, str]:
        """Feed the pasted code to the parked process; (exited cleanly, tail)."""
        try:
            self.proc.stdin.write(code.strip() + "\n")  # type: ignore[union-attr]
            self.proc.stdin.flush()  # type: ignore[union-attr]
        except Exception as exc:  # the process died while the user was pasting
            return False, f"Sign-in process is no longer running: {exc}"
        try:
            self.proc.wait(timeout=_CODE_WAIT_S)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            return False, "Timed out completing sign-in. Try again."
        return self.proc.returncode == 0, self.tail() or "Sign-in failed."


def get_colab_auth_status() -> dict:
    """Whether this machine can talk to Colab, for the Training page.

    Never raises: an unauthenticated or uninstalled CLI is a normal state the
    UI renders as a sign-in box, not a 500.
    """
    binary = colab_cli_path()
    if binary is None:
        return {
            "authenticated": False,
            "installed": False,
            "account": None,
            "login_command": LOGIN_COMMAND,
            "detail": "The Google Colab CLI is not installed on this machine.",
        }
    try:
        out = subprocess.run(
            [binary, *PROBE_ARGS],
            capture_output=True,
            text=True,
            timeout=_PROBE_TIMEOUT_S,
            env=_probe_env(),
            stdin=subprocess.DEVNULL,  # never let it block on the code prompt
        )
    except Exception as exc:
        logger.info("colab %s failed: %s", " ".join(PROBE_ARGS), exc)
        return {
            "authenticated": False,
            "installed": True,
            "account": None,
            "login_command": LOGIN_COMMAND,
            "detail": str(exc),
        }
    text = (out.stdout or "") + (out.stderr or "")
    if out.returncode == 0 and _BALANCE_RE.search(text):
        return {
            "authenticated": True,
            "installed": True,
            "account": None,
            "login_command": LOGIN_COMMAND,
            "detail": "",
        }
    return {
        "authenticated": False,
        "installed": True,
        "account": None,
        "login_command": LOGIN_COMMAND,
        "detail": "Not signed in to Google Colab yet.",
    }


def begin_colab_login() -> dict:
    """Start (or re-use) a parked sign-in and return the URL to open.

    Re-uses an in-flight login rather than starting a second one: each start
    mints a fresh one-time code and invalidates the previous, so a double
    click would otherwise guarantee the user's pasted code is rejected.
    """
    global _pending
    if colab_cli_path() is None:
        raise ValueError("The Google Colab CLI is not installed on this machine.")
    with _lock:
        if _pending is not None and _pending.proc.poll() is None and _pending.url:
            return {"url": _pending.url, "reused": True}
        _pending = _PendingLogin()
        url = _pending.wait_for_url()
        if url:
            return {"url": url, "reused": False}
        tail = _pending.tail()
        _pending = None
    # No consent URL means the CLI found usable credentials and went straight
    # to the command, so there is nothing for the user to approve.
    if get_colab_auth_status()["authenticated"]:
        raise ValueError("This computer is already signed in to Google. Reload the page to start training.")
    raise ValueError(f"Could not start Google sign-in. {tail}".strip())


def finish_colab_login(code: str) -> dict:
    """Feed the pasted authorization code to the parked sign-in."""
    global _pending
    code = (code or "").strip()
    if not code:
        raise ValueError("Paste the code Google gave you.")
    with _lock:
        pending = _pending
        if pending is None or pending.proc.poll() is not None:
            _pending = None
            raise ValueError("That sign-in expired. Click Sign in to Google again.")
        exited_cleanly, tail = pending.submit(code)
        _pending = None
    # The code is spent by the time the token reaches the keyring, so a command
    # that fails *after* that point — a flaky RPC, a stale upgrade check — must
    # not be reported as a rejected code. The stored token is the verdict.
    status = get_colab_auth_status()
    if status["authenticated"]:
        return status
    if exited_cleanly:
        raise ValueError(
            f"Google accepted the code but the sign-in was not saved on this computer. {tail}".strip()
        )
    raise ValueError(tail)
