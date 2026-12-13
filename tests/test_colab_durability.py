"""A Colab run's checkpoints outlive the free GPU, and its result is told truthfully.

Free Colab GPUs are reclaimed mid-run. Everything on the VM goes with them, so
each checkpoint is pushed to a private Hub repo as it is saved; the Jobs list
finds checkpoints there or in the model collected at the end; a slow or failed
`colab` call never ends the run; and a crashed trainer is reported as failed.
"""

from __future__ import annotations

import subprocess
import sys
import tarfile
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from lelab.jobs import JobCheckpoint, JobRecord, JobRegistry, JobTarget
from lelab.runners import colab_driver, colab_vm_train
from lelab.runners.colab_cli import ColabCliJobRunner, model_repo_for, with_hub_checkpoints
from lelab.train import TrainingRequest, build_training_command


def _value(argv: list[str], flag: str) -> str:
    return argv[argv.index(flag) + 1]


def _colab_argv(request: TrainingRequest, repo_id: str | None) -> list[str]:
    runner = ColabCliJobRunner.__new__(ColabCliJobRunner)
    runner._gpu = "T4"
    cmd = runner._driver_cmd("s1", request, "/tmp/out", repo_id)
    import json

    return json.loads(cmd[cmd.index("--argv-json") + 1])


def test_a_colab_run_pushes_every_checkpoint_to_a_private_hub_repo():
    argv = _colab_argv(TrainingRequest(dataset_repo_id="me/blocks"), "me/act_me_blocks_1")
    assert _value(argv, "--save_checkpoint_to_hub") == "true"
    assert _value(argv, "--policy.repo_id") == "me/act_me_blocks_1"
    assert _value(argv, "--policy.private") == "true"
    assert _value(argv, "--policy.push_to_hub") == "true"
    assert argv.count("--policy.push_to_hub") == 1


def test_a_colab_run_uses_the_two_cpus_a_free_gpu_has():
    argv = _colab_argv(TrainingRequest(dataset_repo_id="me/blocks", num_workers=4), "me/r")
    assert _value(argv, "--num_workers") == "2"


def test_local_and_hf_cloud_commands_are_unchanged():
    request = TrainingRequest(dataset_repo_id="me/blocks")
    local = build_training_command(request, "/tmp/out", "python", JobTarget(runner="local"))
    cloud = build_training_command(
        request, "/tmp/out", "python", JobTarget(runner="hf_cloud", flavor="a10g-small")
    )
    assert "--save_checkpoint_to_hub" not in local
    assert _value(local, "--policy.push_to_hub") == "false"
    assert "--policy.repo_id" not in cloud
    assert _value(cloud, "--save_checkpoint_to_hub") == "true"


def test_a_resumed_run_does_not_ask_for_a_second_checkpoint_tree():
    argv = with_hub_checkpoints(["--resume", "true"], "me/r", save_checkpoint=True, resume=True)
    assert "--save_checkpoint_to_hub" not in argv


def test_the_model_repo_name_is_short_and_dated_by_the_job():
    job = "act_chrisvangroll_demo_a_20261212_203527_2026-12-13_16-48-31"
    assert model_repo_for(job, "me", "act") == "me/lelab-act-261213-164831"
    assert model_repo_for("act me/odd", "me", "act") == "me/lelab-act-act-me-odd"


def _colab_record(tmp_path: Path, hf_repo_id: str | None) -> JobRecord:
    return JobRecord(
        id="act_me_1",
        name="ACT",
        state="failed",
        config=TrainingRequest(dataset_repo_id="me/blocks"),
        output_dir=str(tmp_path / "out"),
        started_at=time.time(),
        runner="colab",
        hf_repo_id=hf_repo_id,
    )


def test_a_reclaimed_colab_run_lists_the_checkpoints_on_the_hub(tmp_path, monkeypatch):
    registry = JobRegistry(tmp_path / "root")
    hub = [JobCheckpoint(step=1000, source="hub", ref="me/act_me_1")]
    monkeypatch.setattr(registry, "_list_cloud_cached", lambda repo: hub if repo == "me/act_me_1" else [])
    assert registry._checkpoints_for(_colab_record(tmp_path, "me/act_me_1")) == hub


def test_a_finished_colab_run_lists_the_model_it_collected(tmp_path, monkeypatch):
    registry = JobRegistry(tmp_path / "root")
    monkeypatch.setattr(registry, "_list_cloud_cached", lambda repo: [])
    model = tmp_path / "out/outputs/train/run/checkpoints/010000/pretrained_model"
    model.mkdir(parents=True)
    (model / "config.json").write_text("{}")
    found = registry._checkpoints_for(_colab_record(tmp_path, None))
    assert [c.step for c in found] == [10000]


def _sessions(code: int, stdout: str) -> SimpleNamespace:
    return SimpleNamespace(returncode=code, stdout=stdout)


def test_a_failed_or_slow_sessions_call_never_counts_as_gone():
    assert colab_driver.next_misses(2, None, "s1") == 2
    assert colab_driver.next_misses(2, _sessions(1, ""), "s1") == 2
    assert colab_driver.next_misses(2, _sessions(0, "s1 T4"), "s1") == 0
    assert colab_driver.next_misses(2, _sessions(0, "other"), "s1") == 3


def test_a_cli_timeout_costs_a_poll_not_the_run(monkeypatch):
    def colab(*args, check=True, timeout=0.0):
        raise subprocess.TimeoutExpired("colab", timeout)

    monkeypatch.setattr(colab_driver, "colab", colab)
    assert colab_driver.poll("sessions", timeout=1) is None


def test_the_done_marker_carries_the_trainer_exit_code():
    assert colab_driver.training_exit_code("0\n") == 0
    assert colab_driver.training_exit_code("137\n") == 137
    assert colab_driver.training_exit_code("finished") == 0


class _FakeColab:
    """`colab` as the driver's poll loop sees it, scripted per command."""

    def __init__(self, sessions: list, done: str | None = None):
        self.sessions = list(sessions)
        self.done = done
        self.calls: list[tuple[str, ...]] = []

    def __call__(self, *args, check=True, timeout=0.0):
        self.calls.append(args)
        if args[0] == "sessions":
            result = self.sessions.pop(0) if self.sessions else _sessions(0, "")
            if isinstance(result, BaseException):
                raise result
            return result
        if args[0] == "download" and args[3] == colab_driver.VM_DONE and self.done is not None:
            Path(args[4]).write_text(self.done)
            return _sessions(0, "")
        return _sessions(1, "")


def _run_driver(monkeypatch, tmp_path, fake: _FakeColab) -> tuple[int, list[str]]:
    lines: list[str] = []
    monkeypatch.setattr(colab_driver, "colab", fake)
    monkeypatch.setattr(colab_driver, "emit", lines.append)
    monkeypatch.setattr(colab_driver.time, "sleep", lambda _s: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "colab_driver",
            "--session",
            "s1",
            "--argv-json",
            '["--policy.repo_id", "me/r"]',
            "--output-dir",
            str(tmp_path),
            "--reattach",
        ],
    )
    return colab_driver.main(), lines


def test_the_session_is_only_given_up_after_three_confirmed_misses(monkeypatch, tmp_path):
    fake = _FakeColab(
        [
            subprocess.TimeoutExpired("colab", 120),
            _sessions(1, ""),
            _sessions(0, "other"),
            _sessions(0, "s1"),
            _sessions(0, "other"),
            _sessions(0, "other"),
            _sessions(0, "other"),
        ]
    )
    code, lines = _run_driver(monkeypatch, tmp_path, fake)
    assert code == colab_driver.GPU_RECLAIMED_EXIT
    assert sum(1 for c in fake.calls if c[0] == "sessions") == 7
    assert "[colab] checkpoints saved so far are on Hugging Face: me/r" in lines
    assert ("stop", "-s", "s1") in fake.calls


def test_a_crashed_trainer_is_a_failed_job_not_a_finished_one(monkeypatch, tmp_path):
    code, lines = _run_driver(monkeypatch, tmp_path, _FakeColab([], done="1\n"))
    assert code == 1
    assert any("training stopped with an error (exit code 1)" in line for line in lines)


def test_a_finished_trainer_is_collected_with_exec_file_not_a_flag_colab_lacks(monkeypatch, tmp_path):
    fake = _FakeColab([], done="0\n")
    code, _lines = _run_driver(monkeypatch, tmp_path, fake)
    assert code == 0
    pack = next(c for c in fake.calls if c[0] == "exec")
    assert "-c" not in pack
    assert Path(pack[pack.index("-f") + 1]).read_text() == colab_driver.COLLECT_SCRIPT


def test_the_collect_script_packs_only_the_newest_model(tmp_path):
    root = tmp_path / "checkpoints"
    for step in ("001000", "002000"):
        model = root / step / "pretrained_model"
        model.mkdir(parents=True)
        (model / "config.json").write_text("{}")
    (root / "002000" / "training_state").mkdir()
    tgz = tmp_path / "policy.tgz"
    script = colab_driver.COLLECT_SCRIPT.replace("/content/outputs/train/run/checkpoints", str(root)).replace(
        colab_driver.VM_TGZ, str(tgz)
    )
    subprocess.run([sys.executable, "-c", script], check=True, capture_output=True)
    with tarfile.open(tgz) as archive:
        names = archive.getnames()
    assert "outputs/train/run/checkpoints/002000/pretrained_model/config.json" in names
    assert not any("001000" in n or "training_state" in n for n in names)


@pytest.mark.skipif(sys.platform == "win32", reason="the VM script runs on Colab's Linux")
def test_the_vm_records_the_trainer_exit_code(tmp_path, monkeypatch):
    for name in ("CONTENT", "LOG", "DONE", "FAILED", "PID"):
        default = getattr(colab_vm_train, name)
        monkeypatch.setattr(colab_vm_train, name, tmp_path if name == "CONTENT" else tmp_path / default.name)
    (tmp_path / "train_argv.json").write_text('["/bin/sh", "-c", "exit 3"]')
    monkeypatch.setattr(colab_vm_train.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0))
    assert colab_vm_train.main() == 0
    deadline = time.time() + 10
    while not (tmp_path / "train.done").exists() and time.time() < deadline:
        time.sleep(0.05)
    time.sleep(0.2)
    assert (tmp_path / "train.done").read_text().strip() == "3"


def test_starting_a_colab_run_names_its_hub_repo_from_the_signed_in_user(monkeypatch):
    from lelab.jobs import TrainingMetrics
    from lelab.utils import hf_auth

    monkeypatch.setattr(hf_auth, "cached_whoami", lambda: {"name": "me"})
    spawned: list[list[str]] = []
    monkeypatch.setattr(ColabCliJobRunner, "_spawn_with_env", lambda self, cmd, **kw: spawned.append(cmd))
    runner = ColabCliJobRunner(TrainingMetrics(), Path("/tmp/unused-log.jsonl"))
    runner.start(
        "act_me_blocks_2026-12-13_16-48-31", TrainingRequest(dataset_repo_id="me/blocks"), "/tmp/out"
    )
    assert runner.hf_repo_id() == "me/lelab-act-261213-164831"
    assert "me/lelab-act-261213-164831" in spawned[0][spawned[0].index("--argv-json") + 1]
