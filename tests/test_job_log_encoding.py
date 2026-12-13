"""The job log is UTF-8 on disk whatever the laptop's default encoding is.

On a Windows laptop the default is cp1252, which cannot hold the Colab CLI's
box-drawing characters, so the lines that explained a failed start were
dropped before they reached log.jsonl.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_a_log_line_cp1252_cannot_hold_is_written_and_read_back(tmp_path: Path):
    script = textwrap.dedent(
        f"""
        import sys
        from pathlib import Path
        sys.path.insert(0, {str(ROOT)!r})
        from lelab.jobs import SubprocessJobRunner, TrainingMetrics
        log = Path({str(tmp_path / "log.jsonl")!r})
        runner = SubprocessJobRunner(TrainingMetrics(), log)
        runner._open_log_file()
        runner._consume_lines(["[colab] ERROR: │ Session is not connected │"])
        text = log.read_text(encoding="utf-8")
        assert "│ Session is not connected │" in text, text
        print("ok")
        """
    )
    env = {
        **os.environ,
        "PYTHONUTF8": "0",
        "PYTHONIOENCODING": "cp1252",
        "LC_ALL": "en_US.ISO8859-1",
        "LANG": "en_US.ISO8859-1",
    }
    proc = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, env=env, cwd=tmp_path
    )
    assert proc.stdout.strip().endswith("ok"), proc.stdout + proc.stderr
