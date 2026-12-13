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

"""Google Colab runner — trains on a free Colab GPU from the Training page.

Same shape as HfCloudJobRunner: spawn ONE local subprocess and tail its
stdout. Here that subprocess is colab_driver.py, which drives the `colab` CLI
(allocate a GPU, upload, start detached training, poll, download, release) and
echoes the remote training log to its own stdout — so SubprocessJobRunner's
pump, the metrics parser and the Jobs list need no changes.

The user never types a command. The Hugging Face token already saved in LeLab
is forwarded to the VM as HF_TOKEN, which is what removes the device-code
login the Colab notebook walkthrough used to require.
"""

from __future__ import annotations

import json
import logging
import re
import sys
from pathlib import Path

from huggingface_hub import get_token

from ..jobs import SubprocessJobRunner, TrainingMetrics
from ..train import TrainingRequest, build_training_command

logger = logging.getLogger(__name__)

# Printed by colab_driver once the session exists, so the registry can persist
# it and re-attach after a restart.
_SESSION_RE = re.compile(r"^COLAB_SESSION:\s*(\S+)")

DEFAULT_GPU = "T4"
COLAB_MAX_WORKERS = 2
COLAB_RUN_DIR = "/content/outputs/train/run"
_REPO_NAME_UNSAFE = re.compile(r"[^A-Za-z0-9._-]")
_JOB_STAMP = re.compile(r"(\d{2})(\d{2})-(\d{2})-(\d{2})_(\d{2})-(\d{2})-(\d{2})$")
REPO_NAME_PREFIX = "lelab"


def model_repo_for(job_id: str, username: str, policy_type: str) -> str:
    """The private Hub model repo a Colab run saves into. Kept short, because on
    Windows the repo name is part of every downloaded file's path, and those
    paths may not pass 260 characters."""
    stamp = _JOB_STAMP.search(job_id)
    when = "{1}{2}{3}-{4}{5}{6}".format(*stamp.groups()) if stamp else job_id[-24:]
    policy = _REPO_NAME_UNSAFE.sub("-", policy_type)[:16]
    return f"{username}/{REPO_NAME_PREFIX}-{policy}-{_REPO_NAME_UNSAFE.sub('-', when)}"


def with_hub_checkpoints(argv: list[str], repo_id: str, *, save_checkpoint: bool, resume: bool) -> list[str]:
    """A Colab VM's disk dies with the session, so every checkpoint goes to a private
    Hub repo as it is saved, and the final model is pushed there too."""
    out: list[str] = []
    i = 0
    while i < len(argv):
        if argv[i] in ("--policy.push_to_hub", "--policy.repo_id", "--policy.private"):
            i += 2
            continue
        out.append(argv[i])
        i += 1
    out.extend(["--policy.push_to_hub", "true", "--policy.repo_id", repo_id, "--policy.private", "true"])
    if save_checkpoint and not resume:
        out.extend(["--save_checkpoint_to_hub", "true"])
    return out


def _session_name(job_id: str) -> str:
    """A CLI session name derived from the job id. `colab` keys sessions by
    this name locally (sessions.json), so it is what reattach needs — not the
    Jupyter session UUID."""
    return f"lelab-{job_id}"[:48]


class ColabCliJobRunner(SubprocessJobRunner):
    """Run a training on a free Colab GPU. Single-shot — one per job."""

    def __init__(
        self,
        metrics: TrainingMetrics,
        log_file_path: Path,
        gpu: str = DEFAULT_GPU,
    ) -> None:
        super().__init__(metrics, log_file_path)
        self._gpu = gpu or DEFAULT_GPU
        self._colab_session: str | None = None
        self._hf_repo_id: str | None = None

    def hf_repo_id(self) -> str | None:
        return self._hf_repo_id

    @staticmethod
    def _adapt_for_colab_lerobot(argv: list[str]) -> list[str]:
        """Rewrite the argv for the lerobot Colab installs (0.7), whose CLI
        differs from the 0.6 pin LeLab builds for locally:

        * `--wandb.enable` no longer exists and aborts the run; it is
          `--trackio.enable`.
        * `--dataset.episodes` takes ONE JSON token (`'[0, 1]'`), not a
          sequence of separate arguments.

        Everything else is passed through untouched, so the Training page's
        settings are what actually runs.
        """
        out: list[str] = []
        i = 0
        while i < len(argv):
            tok = argv[i]
            if tok == "--wandb.enable":
                out.extend(["--trackio.enable", argv[i + 1]])
                i += 2
                continue
            if tok.startswith("--wandb."):
                # Every other wandb.* option is equally unknown to 0.7.
                i += 2 if i + 1 < len(argv) and not argv[i + 1].startswith("--") else 1
                continue
            if tok == "--num_workers" and i + 1 < len(argv):
                out.extend(["--num_workers", str(min(int(argv[i + 1]), COLAB_MAX_WORKERS))])
                i += 2
                continue
            if tok == "--dataset.episodes":
                eps = []
                i += 1
                while i < len(argv) and not argv[i].startswith("--"):
                    eps.append(argv[i])
                    i += 1
                out.extend(["--dataset.episodes", "[" + ", ".join(eps) + "]"])
                continue
            out.append(tok)
            i += 1
        return out

    def _driver_cmd(
        self, session: str, config: TrainingRequest, output_dir: str, repo_id: str | None = None
    ) -> list[str]:
        # python3 on the VM, not sys.executable: the command is executed inside
        # the Colab runtime, which has its own interpreter.
        argv = self._adapt_for_colab_lerobot(build_training_command(config, COLAB_RUN_DIR, "python3"))
        if repo_id:
            argv = with_hub_checkpoints(
                argv, repo_id, save_checkpoint=config.save_checkpoint, resume=config.resume
            )
        return [
            sys.executable,
            str(Path(__file__).parent / "colab_driver.py"),
            "--session",
            session,
            "--gpu",
            self._gpu,
            "--argv-json",
            json.dumps(argv),
            "--output-dir",
            output_dir,
        ]

    def _env_with_token(self) -> dict:
        """HF token from the box the user already filled in on the Training
        page (huggingface_hub.get_token reads the same file LeLab writes)."""
        import os

        env = dict(os.environ)
        token = get_token()
        if token:
            env["HF_TOKEN"] = token
        return env

    def start(self, job_id: str, config: TrainingRequest, output_dir: str) -> None:
        from ..utils.hf_auth import cached_whoami

        session = _session_name(job_id)
        self._colab_session = session
        username = (cached_whoami() or {}).get("name")
        if username:
            self._hf_repo_id = model_repo_for(job_id, username, config.policy_type)
        else:
            logger.warning("Colab job %s: not signed in to Hugging Face, checkpoints stay on the GPU", job_id)
        cmd = self._driver_cmd(session, config, output_dir, self._hf_repo_id)
        logger.info("Starting Colab job %s on %s (session %s)", job_id, self._gpu, session)
        self._spawn_with_env(cmd, thread_name=f"colab-job-{job_id}-logs", env=self._env_with_token())

    def reattach(self, session: str, config: TrainingRequest, output_dir: str) -> None:
        """Take the job back over after a LeLab restart. Training runs on the
        VM in its own process group, so it is still going; the driver just
        resumes polling the same session by name."""
        self._colab_session = session
        cmd = self._driver_cmd(session, config, output_dir) + ["--reattach"]
        logger.info("Re-attaching to Colab session %s", session)
        self._spawn_with_env(cmd, thread_name=f"colab-{session}-reattach", env=self._env_with_token())

    def _spawn_with_env(self, cmd: list[str], thread_name: str, env: dict) -> None:
        """_spawn() with HF_TOKEN added to the child environment."""
        import os

        previous = os.environ.copy()
        try:
            os.environ.update({k: v for k, v in env.items() if k not in previous or previous[k] != v})
            self._spawn(cmd, thread_name=thread_name)
        finally:
            for key in set(os.environ) - set(previous):
                os.environ.pop(key, None)
            os.environ.update(previous)

    def _on_line(self, line: str) -> None:
        if self._colab_session is None:
            m = _SESSION_RE.match(line)
            if m:
                self._colab_session = m.group(1)

    @property
    def colab_session(self) -> str | None:
        return self._colab_session

    def stop(self) -> None:
        """Stop the driver, then make sure the remote GPU is actually released
        — otherwise a cancelled job would leave a session assigned."""
        super().stop()
        if self._colab_session:
            try:
                from .colab_driver import colab

                colab("stop", "-s", self._colab_session, check=False, timeout=180)
            except Exception as exc:
                logger.info("colab stop(%s) ignored: %s", self._colab_session, exc)
