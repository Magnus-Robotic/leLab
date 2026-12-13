from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from lelab import jobs, rollout
from lelab.runners import colab_vm_train
from lelab.runners.colab_cli import ColabCliJobRunner, model_repo_for
from lelab.utils import hub_cache

POSTPROCESSOR = "policy_postprocessor_step_0_unnormalizer_processor.safetensors"
SNAPSHOT_SHA = "0" * 40


@pytest.fixture(autouse=True)
def _reset_rollout_globals(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rollout, "inference_active", False)
    monkeypatch.setattr(rollout, "_inference_proc", None)
    monkeypatch.setattr(rollout, "_inference_started_at", None)
    monkeypatch.setattr(rollout, "_inference_rollout_started_at", None)
    monkeypatch.setattr(rollout, "_inference_meta", {})


def _windows_snapshot_file(cache_root: str, repo_id: str) -> str:
    from huggingface_hub.file_download import repo_folder_name

    folder = repo_folder_name(repo_id=repo_id, repo_type="model")
    return "\\".join(
        [
            cache_root,
            folder,
            "snapshots",
            SNAPSHOT_SHA,
            "checkpoints",
            "001000",
            "pretrained_model",
            POSTPROCESSOR,
        ]
    )


def test_the_reported_checkpoint_path_was_over_the_windows_limit():
    old = _windows_snapshot_file(
        r"C:\Users\Leslie\.cache\huggingface\hub",
        "chrisvangroll/act_chrisvangroll_demo_a_20261212_203527_2026-12-13_16-48-31",
    )
    assert len(old) > hub_cache.WINDOWS_MAX_PATH


def test_an_old_long_repo_fits_under_the_short_cache():
    path = _windows_snapshot_file(
        "C:\\" + hub_cache.SHORT_CACHE_NAME,
        "chrisvangroll/act_chrisvangroll_demo_a_20261212_203527_2026-12-13_16-48-31",
    )
    assert len(path) < hub_cache.WINDOWS_MAX_PATH


def test_a_new_repo_fits_even_with_a_long_user_name_and_the_profile_fallback():
    user = "a-very-long-school-user-name-2026"
    repo = model_repo_for("act_" + user + "_pick_lego_2026-12-13_16-48-31", user, "act")
    path = _windows_snapshot_file("C:\\Users\\" + "s" * 20 + "\\.lelab-hf", repo)
    assert len(path) < hub_cache.WINDOWS_MAX_PATH


def test_only_windows_changes_where_models_download(monkeypatch):
    monkeypatch.setattr(hub_cache, "_is_windows", lambda: False)
    assert hub_cache.hub_cache_dir() is None


def test_windows_downloads_to_a_short_folder_at_the_drive_root(monkeypatch, tmp_path):
    monkeypatch.setattr(hub_cache, "_is_windows", lambda: True)
    monkeypatch.delenv("LELAB_HF_CACHE", raising=False)
    monkeypatch.setenv("SYSTEMDRIVE", str(tmp_path / "drive"))
    (tmp_path / "drive").mkdir()
    assert hub_cache.hub_cache_dir() == str(tmp_path / "drive" / hub_cache.SHORT_CACHE_NAME)


def test_a_locked_drive_root_falls_back_to_the_user_folder(monkeypatch, tmp_path):
    monkeypatch.setattr(hub_cache, "_is_windows", lambda: True)
    monkeypatch.delenv("LELAB_HF_CACHE", raising=False)
    blocked = tmp_path / "drive"
    blocked.write_text("not a folder")
    monkeypatch.setenv("SYSTEMDRIVE", str(blocked))
    monkeypatch.setattr(hub_cache.Path, "home", lambda: tmp_path / "home")
    assert hub_cache.hub_cache_dir() == str(tmp_path / "home" / f".{hub_cache.SHORT_CACHE_NAME}")


def test_lelab_hf_cache_overrides_the_folder(monkeypatch, tmp_path):
    monkeypatch.setattr(hub_cache, "_is_windows", lambda: True)
    monkeypatch.setenv("LELAB_HF_CACHE", str(tmp_path / "mine"))
    assert hub_cache.hub_cache_dir() == str(tmp_path / "mine")


def test_hub_checkpoints_download_into_the_short_cache(monkeypatch, tmp_path):
    seen: dict = {}

    def fake_snapshot_download(**kwargs):
        seen.update(kwargs)
        return str(tmp_path)

    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_snapshot_download)
    monkeypatch.setattr(rollout, "hub_cache_dir", lambda: "C:\\lelab-hf")
    rollout._resolve_policy_path("me/repo@checkpoints/001000")
    assert seen["cache_dir"] == "C:\\lelab-hf"
    rollout._resolve_policy_path("me/repo@root")
    assert seen["cache_dir"] == "C:\\lelab-hf"


def test_a_too_long_path_is_named_as_the_cause_not_errno_2(monkeypatch):
    long_name = "C:\\" + "x" * 270

    def fake_snapshot_download(**kwargs):
        raise FileNotFoundError(2, "No such file or directory", long_name)

    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_snapshot_download)
    monkeypatch.setattr(hub_cache, "_is_windows", lambda: True)
    monkeypatch.setattr(rollout, "hub_cache_dir", lambda: None)
    with pytest.raises(RuntimeError, match="longer than Windows allows"):
        rollout._resolve_policy_path("me/repo@checkpoints/001000")
    assert "too long" in rollout._friendly_hint("the folder path is longer than Windows allows")


def test_an_ordinary_missing_file_is_not_called_a_long_path(monkeypatch):
    monkeypatch.setattr(hub_cache, "_is_windows", lambda: True)
    assert hub_cache.path_too_long_message(FileNotFoundError(2, "missing", "C:\\short.txt")) is None
    monkeypatch.setattr(hub_cache, "_is_windows", lambda: False)
    assert hub_cache.path_too_long_message(FileNotFoundError(2, "missing", "/" + "x" * 300)) is None


def _act_model(folder: Path, **extra) -> Path:
    from lerobot.policies.act.configuration_act import ACTConfig

    folder.mkdir(parents=True)
    ACTConfig()._save_pretrained(folder)
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    cfg.update(extra)
    (folder / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (folder / "model.safetensors").write_bytes(b"weights")
    return folder


def test_a_model_from_a_newer_lerobot_loads_on_this_one(monkeypatch, tmp_path):
    from lerobot.configs.policies import PreTrainedConfig

    model = _act_model(tmp_path / "model", dtype=None, optimizer_fused=None)
    with pytest.raises(Exception, match="not valid for ACTConfig"):
        PreTrainedConfig.from_pretrained(model)
    monkeypatch.setattr(rollout, "_compat_root", lambda: tmp_path / "compat")

    usable = Path(rollout._compatible_policy_dir(str(model)))

    assert type(PreTrainedConfig.from_pretrained(usable)).__name__ == "ACTConfig"
    assert (usable / "model.safetensors").read_bytes() == b"weights"
    assert "dtype" in json.loads((model / "config.json").read_text(encoding="utf-8"))
    assert rollout._compatible_policy_dir(str(model)) == str(usable)


def test_a_model_this_lerobot_already_reads_is_run_as_is(monkeypatch, tmp_path):
    model = _act_model(tmp_path / "model")
    monkeypatch.setattr(rollout, "_compat_root", lambda: tmp_path / "compat")
    assert rollout._compatible_policy_dir(str(model)) == str(model)
    assert not (tmp_path / "compat").exists()


def test_an_unknown_policy_type_is_run_as_is(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text('{"type": "my_plugin", "extra": 1}', encoding="utf-8")
    assert rollout._compatible_policy_dir(str(model), fields_for=lambda _t: None) == str(model)


def test_version_skew_gets_a_plain_hint():
    hint = rollout._friendly_hint(
        "draccus.utils.DecodingError: The fields `dtype` are not valid for ACTConfig"
    )
    assert "newer LeRobot" in hint


def test_the_run_page_learns_the_device_so_it_can_warn_about_slow_computers(monkeypatch):
    monkeypatch.setattr(rollout, "inference_active", True)
    monkeypatch.setattr(rollout, "_inference_proc", SimpleNamespace(poll=lambda: None))
    monkeypatch.setattr(rollout, "_inference_started_at", 1.0)
    monkeypatch.setattr(rollout, "_inference_meta", {"device": "cpu", "duration_s": 30})
    assert rollout.handle_inference_status()["device"] == "cpu"


def test_a_crashed_run_is_reported_as_failed_with_its_reason(monkeypatch, tmp_path):
    log = tmp_path / "run.log"
    log.write_text(
        "Traceback (most recent call last):\n"
        "draccus.utils.DecodingError: The fields `dtype` are not valid for ACTConfig\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(rollout, "inference_active", True)
    monkeypatch.setattr(rollout, "_inference_proc", SimpleNamespace(poll=lambda: 1, returncode=1))
    monkeypatch.setattr(rollout, "_inference_meta", {"log_path": str(log)})
    status = rollout.handle_inference_status()
    assert status["outcome"] == "failed"
    assert "not valid for ACTConfig" in status["error"]
    assert "newer LeRobot" in status["hint"]


def test_colab_installs_the_lerobot_its_training_command_is_written_for():
    assert colab_vm_train.LEROBOT_ON_COLAB == "lerobot[dataset]==0.7.1"
    assert "(0.7)" in ColabCliJobRunner._adapt_for_colab_lerobot.__doc__


def test_a_reclaimed_gpu_reads_as_interrupted_at_its_step():
    message = jobs.colab_reclaimed_message(jobs.TrainingMetrics(current_step=1676, total_steps=5000))
    assert "at step 1,676 of 5,000" in message
    assert "still listed" in message


def test_the_watchdog_marks_a_reclaimed_colab_run_interrupted(tmp_path, monkeypatch):
    from lelab.runners.colab_driver import GPU_RECLAIMED_EXIT
    from lelab.train import TrainingRequest

    registry = jobs.JobRegistry(tmp_path / "root")
    registry._stop_watchdog.set()
    record = jobs.JobRecord(
        id="act_me_1",
        name="ACT",
        state="running",
        config=TrainingRequest(dataset_repo_id="me/blocks"),
        output_dir=str(tmp_path / "out"),
        started_at=0.0,
        runner="colab",
        metrics=jobs.TrainingMetrics(current_step=1676, total_steps=5000),
    )
    runner = SimpleNamespace(
        is_running=lambda: False,
        returncode=lambda: GPU_RECLAIMED_EXIT,
        wandb_run_url=lambda: None,
        colab_session="lelab-act_me_1",
        metrics=record.metrics,
    )
    registry._records[record.id] = record
    registry._runners[record.id] = runner
    registry._tick()
    assert record.state == "interrupted"
    assert "step 1,676 of 5,000" in record.error_message


def test_old_job_logs_lose_any_saved_hugging_face_key(tmp_path):
    log = tmp_path / "log.jsonl"
    secret = "hf_" + "A1b2C3d4" * 5
    log.write_text(
        json.dumps({"message": f"colab exec --env HF_TOKEN={secret} failed"}) + "\n", encoding="utf-8"
    )
    assert jobs.scrub_hf_tokens(log) is True
    assert secret not in log.read_text(encoding="utf-8")
    assert "hf_***" in log.read_text(encoding="utf-8")
    assert jobs.scrub_hf_tokens(log) is False


def test_a_job_file_written_by_an_older_windows_build_still_loads(tmp_path):
    meta = tmp_path / "job.json"
    meta.write_bytes('{"name": "caf\xe9"}'.encode("cp1252"))
    assert json.loads(jobs._read_meta_text(meta))["name"].startswith("caf")


def test_the_jobs_page_survives_a_key_without_job_read(client, monkeypatch):
    from lelab import server

    def list_jobs():
        raise RuntimeError("403 Forbidden: missing permissions: job.read")
        yield

    api = SimpleNamespace(list_jobs=list_jobs, list_models=lambda **kw: iter(()))
    monkeypatch.setattr(server, "cached_whoami", lambda: {"name": "me", "orgs": []})
    monkeypatch.setattr(server, "shared_hf_api", lambda: api)
    response = client.get("/jobs/hub")
    assert response.status_code == 200
    assert response.json()["jobs"] == []


@pytest.mark.skipif(os.name == "nt", reason="checks the non-Windows default stays untouched")
def test_mac_and_linux_keep_the_default_hugging_face_cache():
    assert hub_cache.hub_cache_dir() is None
