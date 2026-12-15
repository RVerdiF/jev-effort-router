"""The per-home cut of the settings block: the migration script's own round-trip.

``scripts/global_config_migration.py`` edits real ``config.yaml`` files line by line, so its
``selftest`` subcommand builds a temp root home with comments, a sibling key (``allow_tool_override``)
and a second plugin entry, then proves plan → apply → apply-again → rollback one → rollback all and
the two refusal guards. It needs ``ruamel.yaml`` (the Hermes runtime interpreter has it); the
plugin's own test venv does not, where this test is skipped rather than faked.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "global_config_migration.py"


def test_the_migration_selftest_round_trip():
    pytest.importorskip("ruamel.yaml")
    done = subprocess.run(
        [sys.executable, str(SCRIPT), "selftest"], capture_output=True, text=True, timeout=120
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert "selftest ok" in done.stdout
