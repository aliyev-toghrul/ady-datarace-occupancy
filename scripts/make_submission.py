"""Final submission build + audit checks (AGENTS.md §9 items 3, 6, 7, 8). Calendar v2.

Usage: uv run python scripts/make_submission.py [--out DIR]

Fits each final candidate on the full training history (all dates < 2026-03-01) and predicts
test.csv. Writes <out>/ady_<model>_calv2.csv (gitignored) and prints a JSON audit record:
D2 checks (shuffled order, random subset, single rows), determinism, H11b bit-identity outside
709/710, submission-format validation, SHA-256 of each file, runtime and peak RSS.
Deterministic: no randomness in the models; the D2 sampling uses a fixed seed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

from ady.baselines import b3_level_profile  # noqa: E402
from ady.calendar import CALENDAR_VERSION, calendar_table  # noqa: E402
from ady.data import RAW, load  # noqa: E402
from ady.regime import REGIME_TRAINS, regime_ratio  # noqa: E402
from ady.route_prior import b5_route_prior  # noqa: E402
from ady.submission import validate_submission  # noqa: E402

CUTOFF = "2026-03-01"
H = {"half_life": 56}
H11B = H | {"prior": "global", "m_level": 10, "regime": True, "regime_glob": "raw"}
H17B = H | {"young_ml": 0, "young_mf": 1}  # slot-2 candidate (EVAL-001): own level + dow contrast for 27/28
S709 = H17B | {"season709": "route"}  # TASK-010 D1: H17b + Qəbələ month-of-year season on 709/710
S709_NAME = "B3_h56+H17b+S709"
CANDIDATES = {
    "B3_h56": lambda hist, rows: b3_level_profile(hist, rows, CUTOFF, H),
    "B3_h56+H11b": lambda hist, rows: b5_route_prior(hist, rows, CUTOFF, H11B),
    "B3_h56+H17b": lambda hist, rows: b3_level_profile(hist, rows, CUTOFF, H17B),
    S709_NAME: lambda hist, rows: b3_level_profile(hist, rows, CUTOFF, S709),
}


def predict(name: str, hist: pd.DataFrame, rows: pd.DataFrame) -> np.ndarray:
    p = np.asarray(CANDIDATES[name](hist, rows.reset_index(drop=True)), dtype=float)
    assert len(p) == len(rows) and np.isfinite(p).all(), name
    return np.clip(p, 0, None)


def d2_checks(name: str, hist: pd.DataFrame, test: pd.DataFrame, full: np.ndarray) -> dict:
    """A row's prediction must not depend on any other test row (organizer clarification D2)."""
    rng = np.random.default_rng(0)
    out = {}
    perm = rng.permutation(len(test))
    p = predict(name, hist, test.iloc[perm])
    back = np.empty_like(p)
    back[perm] = p
    out["shuffled_order_equal"] = bool(np.array_equal(back, full))
    sub = np.sort(rng.choice(len(test), size=len(test) // 2, replace=False))
    out["random_half_subset_equal"] = bool(np.array_equal(predict(name, hist, test.iloc[sub]), full[sub]))
    singles = [0, len(test) - 1, *rng.choice(len(test), size=18, replace=False).tolist()]
    out["single_rows_checked"] = len(singles)
    out["single_rows_equal"] = bool(all(predict(name, hist, test.iloc[[i]])[0] == full[i] for i in singles))
    out["deterministic_rerun_equal"] = bool(np.array_equal(predict(name, hist, test), full))
    return out


def s709_audit(path: Path, test: pd.DataFrame, P: dict) -> dict:
    """TASK-011 audit of the D1 file. Aggregates only."""
    ids = pd.read_csv(path, dtype={"id": str}, usecols=["id"])["id"]
    sample = pd.read_csv(RAW / "sample_submission.csv", dtype={"id": str}, usecols=["id"])["id"]
    new, h17, b3 = P[S709_NAME], P["B3_h56+H17b"], P["B3_h56"]
    q = test.train_n.isin(REGIME_TRAINS).to_numpy()
    grp = np.select([test.train_n.isin((27, 28)), q], ["27/28", "709/710"], "731-734")
    win = np.where(test.trip_date < "2026-04-16", "public", "private")
    means = pd.DataFrame({"g": grp + " " + win} | P).groupby("g").mean().round(6)
    return {
        "rows": len(ids),
        "checks": {
            "rows_8014": len(ids) == 8014,
            "ids_equal_test_set": set(ids) == set(test["id"].astype(str)),
            "ids_equal_sample_set": set(ids) == set(sample),
            "same_order_as_sample": bool(np.array_equal(ids.to_numpy(), sample.to_numpy())),
            "finite": bool(np.isfinite(new).all()),
            "min_ge_0_max_le_1.2": bool(new.min() >= 0 and new.max() <= 1.2),
            "non_709_710_bit_identical_to_h17b": bool(np.array_equal(new[~q], h17[~q])),
            "all_709_710_rows_differ": bool((new[q] != h17[q]).all()),
        },
        "rows_differing_from_h17b": int((new != h17).sum()),
        "max": round(float(new.max()), 6),
        "mean_by_group_window": means.to_dict(),
        "pearson_vs_h17b": round(float(np.corrcoef(new, h17)[0, 1]), 6),
        "pearson_vs_b3_h56": round(float(np.corrcoef(new, b3)[0, 1]), 6),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "submissions"))
    out_dir = Path(ap.parse_args().out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    assert CALENDAR_VERSION == "v2"
    train, test = load("train"), load("test")
    # information cutoff: history strictly before the cutoff, test on/after it
    assert train.trip_date.max() < pd.Timestamp(CUTOFF) <= test.trip_date.min()
    assert test.trip_date.isin(calendar_table().index).all(), "test date outside the calendar"
    assert "occupancy" not in test.columns

    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "src", "scripts"], cwd=ROOT,
                                capture_output=True, text=True).stdout.strip())
    rec: dict = {"git": sha, "dirty_src_or_scripts": dirty, "calendar": CALENDAR_VERSION, "cutoff": CUTOFF,
                 "train_rows": len(train), "test_rows": len(test),
                 "rho_709_710": round(regime_ratio(train), 6), "models": {}}
    P = {}
    for name in CANDIDATES:
        P[name] = predict(name, train, test)
        sub = pd.DataFrame({"id": test["id"].astype(str), "occupancy": P[name]})
        errors = validate_submission(sub, test["id"])
        path = out_dir / f"ady_{name.replace('+', '_')}_calv2.csv"
        sub.to_csv(path, index=False)
        rec["models"][name] = {
            "file": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "format_errors": errors,
            "readback_format_errors": validate_submission(pd.read_csv(path, dtype={"id": str}), test["id"]),
            "mean": round(float(P[name].mean()), 6), "min": round(float(P[name].min()), 6),
            "max": round(float(P[name].max()), 6),
            "d2": d2_checks(name, train, test, P[name]),
        }
    other = ~test.train_n.isin(REGIME_TRAINS).to_numpy()
    rec["h11b_non_709_710_bit_identical_to_b3"] = bool(np.array_equal(P["B3_h56+H11b"][other], P["B3_h56"][other]))
    q = ~other
    rec["709_710_rows"] = int(q.sum())
    rec["709_710_mean_pred"] = {n: round(float(P[n][q].mean()), 6) for n in P}
    gq = test.train_n.isin((27, 28)).to_numpy()
    rec["h17b_non_27_28_bit_identical_to_b3"] = bool(np.array_equal(P["B3_h56+H17b"][~gq], P["B3_h56"][~gq]))
    rec["27_28_rows"] = int(gq.sum())
    wkend = (test.trip_date.dt.day_of_week >= 5).to_numpy()
    rec["27_28_mean_pred"] = {n: {"weekday": round(float(P[n][gq & ~wkend].mean()), 6),
                                  "weekend": round(float(P[n][gq & wkend].mean()), 6)} for n in P}
    rec["s709_audit"] = s709_audit(out_dir / f"ady_{S709_NAME.replace('+', '_')}_calv2.csv", test, P)
    rec["runtime_s"] = round(time.perf_counter() - t0, 1)
    rec["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    print(json.dumps(rec, indent=2))
    ok = (all(not m["format_errors"] and not m["readback_format_errors"] and all(v for k, v in m["d2"].items()
              if k != "single_rows_checked") for m in rec["models"].values())
          and rec["h11b_non_709_710_bit_identical_to_b3"] and rec["h17b_non_27_28_bit_identical_to_b3"]
          and all(rec["s709_audit"]["checks"].values()))
    print("ALL CHECKS PASS" if ok else "CHECK FAILURE")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
