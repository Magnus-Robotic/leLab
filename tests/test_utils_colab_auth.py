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
"""Tests for lelab.utils.colab_auth — driving the Colab CLI's sign-in from the UI.

Exercised against a stand-in `colab` binary that models google-colab-cli 0.8.0,
including the part that broke sign-in in production: `colab whoami` calls
`creds.refresh()` on every run (commands/utility.py), and Google rejects that
refresh_token grant because it carries the CLI's hardcoded PUBLIC_SCOPES, so
`whoami` exits non-zero even when the pasted code was accepted and the token
was stored. Any command LeLab drives sign-in with has to survive that.
"""

from __future__ import annotations

import stat
import sys
from pathlib import Path

import pytest

GOOD_CODE = "4/0AXparrotcodefromgoogle"

_FAKE_COLAB = '''#!{python}
import json
import os
import sys

TOKEN_FILE = os.environ["FAKE_COLAB_TOKEN_FILE"]
GOOD_CODE = {good_code!r}

CONSENT_URL = (
    "https://accounts.google.com/o/oauth2/auth?response_type=code"
    "&client_id=764086051850-fake.apps.googleusercontent.com"
    "&redirect_uri=https%3A%2F%2Fsdk.cloud.google.com%2Fapplicationdefaultauthcode.html"
    "&state=dC961yez7qSxWrLrMeQWcsQaNcY8JU&prompt=consent&token_usage=remote"
)
REFRESH_ERROR = (
    "[colab] whoami: failed to refresh credentials: "
    "('invalid_scope: Bad Request', {{'error': 'invalid_scope', "
    "'error_description': 'Bad Request'}})"
)


def authorize():
    """colab_cli.auth._get_google_auth_credentials + _run_remote_flow."""
    if os.path.exists(TOKEN_FILE):
        return
    sys.stderr.write("\\nTo authorize colab-cli, visit this URL in any browser:\\n\\n")
    sys.stderr.write("  " + CONSENT_URL + "\\n\\n")
    sys.stderr.write("After approving, Google will display an authorization code.\\n")
    sys.stderr.flush()
    sys.stdout.write("Enter the authorization code: ")
    sys.stdout.flush()
    line = sys.stdin.readline()
    if not line:
        sys.stderr.write("EOFError: EOF when reading a line\\n")
        sys.exit(1)
    if line.strip() != GOOD_CODE:
        sys.stderr.write("oauthlib.oauth2.rfc6749.errors.InvalidGrantError: invalid_grant\\n")
        sys.exit(1)
    with open(TOKEN_FILE, "w") as fh:
        json.dump({{"refresh_token": "fake-refresh-token"}}, fh)


command = sys.argv[1] if len(sys.argv) > 1 else ""
authorize()

if command == "whoami":
    sys.stderr.write(REFRESH_ERROR + "\\n")
    sys.exit(1)
if command == "usage":
    sys.stdout.write("Current balance: 0.00 compute units\\n")
    sys.stdout.write("Usage rate: 0.00/hr\\n")
    sys.stdout.write("Active assignments: 0\\n")
    sys.exit(0)
sys.stderr.write("[colab] No such command '" + command + "'.\\n")
sys.exit(2)
'''


@pytest.fixture
def token_file(tmp_path: Path) -> Path:
    """Stand-in for the OS keyring entry the CLI stores its token in."""
    return tmp_path / "keyring-token.json"


@pytest.fixture
def fake_colab(tmp_path: Path, token_file: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    from lelab.utils import colab_auth

    binary = tmp_path / "colab"
    binary.write_text(_FAKE_COLAB.format(python=sys.executable, good_code=GOOD_CODE))
    binary.chmod(binary.stat().st_mode | stat.S_IEXEC)

    monkeypatch.setenv("FAKE_COLAB_TOKEN_FILE", str(token_file))
    monkeypatch.setattr(colab_auth, "colab_cli_path", lambda: str(binary))
    monkeypatch.setattr(colab_auth, "_pending", None)
    return binary


@pytest.fixture
def signed_in(fake_colab: Path, token_file: Path) -> Path:
    token_file.write_text('{"refresh_token": "fake-refresh-token"}')
    return fake_colab


def test_pasting_the_code_signs_the_user_in(fake_colab: Path, token_file: Path) -> None:
    from lelab.utils.colab_auth import begin_colab_login, finish_colab_login

    started = begin_colab_login()
    assert "accounts.google.com" in started["url"]

    status = finish_colab_login(GOOD_CODE)

    assert token_file.exists()
    assert status["authenticated"] is True
    assert status["installed"] is True


def test_status_is_signed_in_once_the_token_is_stored(signed_in: Path) -> None:
    from lelab.utils.colab_auth import get_colab_auth_status

    status = get_colab_auth_status()

    assert status["authenticated"] is True
    assert "invalid_scope" not in status["detail"]


def test_a_signed_in_machine_is_not_told_sign_in_could_not_start(signed_in: Path) -> None:
    from lelab.utils.colab_auth import begin_colab_login

    with pytest.raises(ValueError) as excinfo:
        begin_colab_login()

    message = str(excinfo.value)
    assert "already signed in" in message.lower()
    assert "could not start" not in message.lower()
    assert "invalid_scope" not in message


def test_a_wrong_code_is_still_rejected(fake_colab: Path, token_file: Path) -> None:
    from lelab.utils.colab_auth import begin_colab_login, finish_colab_login

    begin_colab_login()

    with pytest.raises(ValueError):
        finish_colab_login("not-the-code-google-showed")

    assert not token_file.exists()


def test_status_is_not_signed_in_before_anyone_signs_in(fake_colab: Path) -> None:
    from lelab.utils.colab_auth import get_colab_auth_status

    status = get_colab_auth_status()

    assert status["authenticated"] is False
    assert status["installed"] is True


def test_status_reports_a_missing_cli_without_raising(monkeypatch: pytest.MonkeyPatch) -> None:
    from lelab.utils import colab_auth

    monkeypatch.setattr(colab_auth, "colab_cli_path", lambda: None)

    status = colab_auth.get_colab_auth_status()

    assert status == {
        "authenticated": False,
        "installed": False,
        "account": None,
        "login_command": colab_auth.LOGIN_COMMAND,
        "detail": "The Google Colab CLI is not installed on this machine.",
    }


def test_sign_in_never_shells_out_to_the_whoami_debug_command(fake_colab: Path) -> None:
    """`colab whoami` is hidden, developer-only, and force-refreshes; the
    stand-in makes it exit 1 the way the real one does, so nothing LeLab runs
    may depend on it."""
    from lelab.utils import colab_auth

    assert "whoami" not in colab_auth.LOGIN_COMMAND
    assert "whoami" not in colab_auth.PROBE_ARGS
