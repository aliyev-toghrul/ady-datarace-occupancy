"""Submission format gate (specs/competition_intelligence.md §4).

Usage: python -m ady.submission <submission.csv> <test.csv>
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd


def validate_submission(sub: pd.DataFrame, test_ids: pd.Series) -> list[str]:
    errors: list[str] = []
    if list(sub.columns) != ["id", "occupancy"]:
        errors.append(f"columns must be exactly ['id', 'occupancy'], got {list(sub.columns)}")
        return errors
    if sub["id"].duplicated().any():
        errors.append(f"{int(sub['id'].duplicated().sum())} duplicate ids")
    expected, got = set(test_ids.astype(str)), set(sub["id"].astype(str))
    if missing := expected - got:
        errors.append(f"{len(missing)} test ids missing")
    if extra := got - expected:
        errors.append(f"{len(extra)} ids not in test")
    occ = pd.to_numeric(sub["occupancy"], errors="coerce")
    if occ.isna().any() or not np.all(np.isfinite(occ.to_numpy(dtype=float, na_value=np.nan))):
        errors.append("occupancy has blank/NaN/non-numeric/inf values")
    elif (occ < 0).any():
        errors.append(f"{int((occ < 0).sum())} negative predictions (clip to 0 before submitting)")
    return errors


def main(argv: list[str]) -> int:
    sub_path, test_path = argv
    sub = pd.read_csv(sub_path, dtype={"id": str})
    test = pd.read_csv(test_path, dtype={"id": str}, usecols=["id"])
    errors = validate_submission(sub, test["id"])
    for e in errors:
        print(f"FAIL: {e}")
    if not errors:
        print(f"OK: {len(sub)} rows; occupancy min={sub['occupancy'].min():.4f} max={sub['occupancy'].max():.4f}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
