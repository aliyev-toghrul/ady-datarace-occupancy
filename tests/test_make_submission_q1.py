"""TASK-017 Part 1: the --q1 build path writes a valid, row-independent Q1 file (aggregates only)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import make_submission as ms  # noqa: E402
from ady.data import load  # noqa: E402


def test_build_q1_all_checks(tmp_path):
    rec = {"models": {}}
    assert ms.build_q1(tmp_path, load("train"), load("test"), rec)
    m = rec["models"][ms.Q1_NAME]
    assert all(m["checks"].values()) and m["gated_rows"] == 6344 and len(m["sha256"]) == 64
    assert (tmp_path / f"ady_{ms.Q1_NAME}.csv").exists()
