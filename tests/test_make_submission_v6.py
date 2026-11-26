"""TASK-022: the --f3 / --f2 build paths write valid, row-independent, reproducible files (aggregates only)."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import make_submission as ms  # noqa: E402
from ady.data import load  # noqa: E402


@pytest.mark.parametrize("key,changed_beyond_core", [("f3", False), ("f2", True)])
def test_build_finalist_all_checks(tmp_path, key, changed_beyond_core):
    rec = {"models": {}}
    ok = ms.build_finalist(key, tmp_path, load("train"), load("test"), rec)
    name = ms.FINALISTS[key][0]
    m = rec["models"][name]
    assert ok and all(m["checks"].values()), [k for k, v in m["checks"].items() if not v]
    assert (tmp_path / f"ady_{name}.csv").exists() and len(m["sha256"]) == 64
    # core rows (6344) differ from M3a; F2 also moves 27/28
    assert (m["rows_differing_from_m3a"] > 6344) == changed_beyond_core
