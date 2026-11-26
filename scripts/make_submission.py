"""Final submission build + audit checks (AGENTS.md §9 items 3, 6, 7, 8). Calendar v2.

Usage: uv run python scripts/make_submission.py [--out DIR] [--q1 | --f3 | --f2]

--f3 / --f2 (TASK-022, APPROVE_CSV in REVIEW-021) build ONLY ady_v6_F3_shallow_bag.csv / ady_v6_F2_ens_ram27.csv
(ady.finalists_v6), with the same kind of checks as --q1 and a cross-check against the TASK-021 saved predictions
(logs/v6_t021_preds.npz, local and untracked; skipped and reported when absent).

--q1 (TASK-017, APPROVE_CSV in REVIEW-016) builds ONLY submissions/ady_v6_Q1_poisson_gated.csv: the TASK-016 Q1
model (count_ens LGBM Poisson on the mature daily trains, M3a elsewhere), fitted once; the D2 checks reuse the fitted
model, and determinism is a second, independent fit. Without the flag the original build is unchanged.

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


Q1_NAME = "v6_Q1_poisson_gated"


def q1_fit(train: pd.DataFrame):
    from ady.count_ens import CountEnsemble
    return CountEnsemble().fit(train, CUTOFF, families=("LGBM_poisson",))


def q1_predict(model, train: pd.DataFrame, rows: pd.DataFrame) -> np.ndarray:
    p = model.predict(train, rows.reset_index(drop=True), CUTOFF, names=("Q1_poisson_gated",))["Q1_poisson_gated"]
    p = np.asarray(p, dtype=float)
    assert len(p) == len(rows) and np.isfinite(p).all()
    return np.clip(p, 0, None)


def build_q1(out_dir: Path, train: pd.DataFrame, test: pd.DataFrame, rec: dict) -> bool:
    """Q1 CSV + aggregate audit. Never prints rows."""
    from ady.direct_horizon import m3a
    model = q1_fit(train)
    full = q1_predict(model, train, test)
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(test))
    back = np.empty_like(full)
    back[perm] = q1_predict(model, train, test.iloc[perm])
    sub_idx = np.sort(rng.choice(len(test), size=len(test) // 2, replace=False))
    singles = [0, len(test) - 1, *rng.choice(len(test), size=18, replace=False).tolist()]
    d2 = {"shuffled_order_equal": bool(np.array_equal(back, full)),
          "random_half_subset_equal": bool(np.array_equal(q1_predict(model, train, test.iloc[sub_idx]), full[sub_idx])),
          "single_rows_equal": bool(all(q1_predict(model, train, test.iloc[[i]])[0] == full[i] for i in singles)),
          "independent_refit_equal": bool(np.array_equal(q1_predict(q1_fit(train), train, test), full))}
    sub = pd.DataFrame({"id": test["id"].astype(str), "occupancy": full})
    errors = validate_submission(sub, test["id"])
    path = out_dir / f"ady_{Q1_NAME}.csv"
    sub.to_csv(path, index=False)
    ids = pd.read_csv(path, dtype={"id": str}, usecols=["id"])["id"]
    sample = pd.read_csv(RAW / "sample_submission.csv", dtype={"id": str}, usecols=["id"])["id"]
    gate = sorted(int(t) for t in model.gate)
    anchor = m3a(train, test.reset_index(drop=True), CUTOFF)
    on = test.train_n.isin(gate).to_numpy()
    grp = np.select([test.train_n.isin((27, 28)), test.train_n.isin((709, 710))], ["27/28", "709/710"], "731-734")
    by_train = pd.DataFrame({"t": test.train_n.to_numpy(), "p": full}).groupby("t").p.agg(
        ["count", "mean", "std", "min", "max"]).round(4)
    by_month = pd.DataFrame({"g": grp, "m": test.trip_date.dt.month.to_numpy(), "p": full}).groupby(
        ["g", "m"]).p.mean().round(4)
    checks = {"rows_8014": len(ids) == 8014, "same_order_as_test": bool(np.array_equal(ids.to_numpy(),
                                                                                       test["id"].astype(str).to_numpy())),
              "same_order_as_sample": bool(np.array_equal(ids.to_numpy(), sample.to_numpy())),
              "finite": bool(np.isfinite(full).all()), "ge_0": bool(full.min() >= 0),
              "gate_is_731_734": gate == [731, 732, 733, 734],
              "non_gated_rows_equal_m3a": bool(np.array_equal(full[~on], np.clip(anchor[~on], 0, None))),
              "format_errors_none": not errors,
              "readback_format_errors_none": not validate_submission(pd.read_csv(path, dtype={"id": str}), test["id"]),
              **d2}
    rec["models"][Q1_NAME] = {
        "file": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "best_iter": model.best_iter,
        "checks": checks, "gated_rows": int(on.sum()), "n_above_1": int((full > 1).sum()),
        "by_train": {str(k): v for k, v in by_train.to_dict("index").items()},
        "mean_by_group_month": {f"{g} {m}": v for (g, m), v in by_month.items()},
        "rms_diff_vs_m3a_gated": round(float(np.sqrt(np.mean((full - anchor)[on] ** 2))), 6)}
    return all(checks.values())


FINALISTS = {"f3": ("v6_F3_shallow_bag", "F3_q1_shallow_bag"), "f2": ("v6_F2_ens_ram27", "F2_ens_ram27")}
T021_PREDS = ROOT / "logs" / "v6_t021_preds.npz"


def finalist_predict(model, config: str, train: pd.DataFrame, rows: pd.DataFrame) -> np.ndarray:
    p = np.asarray(model.predict(train, rows.reset_index(drop=True), CUTOFF)[config], dtype=float)
    assert len(p) == len(rows) and np.isfinite(p).all() and (p >= 0).all()
    return p


def build_finalist(key: str, out_dir: Path, train: pd.DataFrame, test: pd.DataFrame, rec: dict) -> bool:
    """F3 or F2 CSV + aggregate audit. Never prints rows."""
    from ady import finalists_v6 as F
    from ady import ramadan as R
    from ady.direct_horizon import m3a
    name, config = FINALISTS[key]
    model = F.fit(train, CUTOFF)
    full = finalist_predict(model, config, train, test)
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(test))
    back = np.empty_like(full)
    back[perm] = finalist_predict(model, config, train, test.iloc[perm])
    sub_idx = np.sort(rng.choice(len(test), size=len(test) // 2, replace=False))
    ys = np.flatnonzero(test.train_n.isin((27, 28)).to_numpy())
    singles = [0, len(test) - 1, int(ys[0]), int(ys[-1]), *rng.choice(len(test), size=18, replace=False).tolist()]
    d2 = {"shuffled_order_equal": bool(np.array_equal(back, full)),
          "random_half_subset_equal": bool(np.array_equal(
              finalist_predict(model, config, train, test.iloc[sub_idx]), full[sub_idx])),
          "single_rows_equal": bool(all(
              finalist_predict(model, config, train, test.iloc[[i]])[0] == full[i] for i in singles)),
          "independent_refit_equal": bool(np.array_equal(
              finalist_predict(F.fit(train, CUTOFF), config, train, test), full))}
    sub = pd.DataFrame({"id": test["id"].astype(str), "occupancy": full})
    errors = validate_submission(sub, test["id"])
    path = out_dir / f"ady_{name}.csv"
    sub.to_csv(path, index=False)
    back_df = pd.read_csv(path, dtype={"id": str})
    sample = pd.read_csv(RAW / "sample_submission.csv", dtype={"id": str}, usecols=["id"])["id"]
    gate = sorted(int(t) for t in model.gate)
    rows = test.reset_index(drop=True)
    anchor = m3a(train, rows, CUTOFF)
    core = test.train_n.isin(gate).to_numpy()
    young = test.train_n.isin((27, 28)).to_numpy()
    anchored = ~core & ~young if key == "f2" else ~core
    checks = {"rows_8014": len(back_df) == 8014,
              "same_order_as_test": bool(np.array_equal(back_df["id"].to_numpy(), test["id"].astype(str).to_numpy())),
              "same_order_as_sample": bool(np.array_equal(back_df["id"].to_numpy(), sample.to_numpy())),
              "finite": bool(np.isfinite(full).all()), "ge_0": bool(full.min() >= 0),
              "gate_is_731_734": gate == [731, 732, 733, 734],
              "rows_outside_models_equal_m3a": bool(np.array_equal(full[anchored], anchor[anchored])),
              "format_errors_none": not errors,
              "readback_format_errors_none": not validate_submission(back_df, test["id"]),
              "readback_values_exact": bool(np.array_equal(back_df.occupancy.to_numpy(), full)), **d2}
    if key == "f2":
        checks["27_28_equal_ramadan_adjusted"] = bool(np.array_equal(
            full[young], R.adjusted(train, rows[young], CUTOFF, model.factors)))
    cross = None
    if T021_PREDS.exists():
        cross = float(np.max(np.abs(back_df.occupancy.to_numpy() - np.load(T021_PREDS)[f"{config}|test"])))
        checks["csv_equals_t021_saved_predictions"] = cross == 0.0
    grp = np.select([young, test.train_n.isin((709, 710))], ["27/28", "709/710"], "731-734")
    d = test.trip_date
    period = np.select([d <= "2026-03-19", d <= "2026-03-31", d.dt.month == 4, d.dt.month == 5],
                       ["1 Mar 1-19", "2 Mar 20-31", "3 Apr", "4 May"], "5 Jun")
    by_train = pd.DataFrame({"t": test.train_n.to_numpy(), "p": full}).groupby("t").p.agg(
        ["count", "mean", "std", "min", "max"]).round(4)
    by_period = pd.DataFrame({"g": grp, "m": period, "p": full}).groupby(["g", "m"]).p.mean().round(4)
    rec["models"][name] = {
        "file": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "best_iter": model.best_iter,
        "checks": checks, "max_abs_diff_vs_t021": cross, "n_above_1": int((full > 1).sum()),
        "rows_differing_from_m3a": int((full != anchor).sum()),
        "by_train": {str(k): v for k, v in by_train.to_dict("index").items()},
        "mean_by_group_period": {f"{g} {m}": v for (g, m), v in by_period.items()}}
    return all(checks.values())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "submissions"))
    which = ap.add_mutually_exclusive_group()
    which.add_argument("--q1", action="store_true")
    which.add_argument("--f3", action="store_true")
    which.add_argument("--f2", action="store_true")
    args = ap.parse_args()
    out_dir = Path(args.out)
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
    if args.q1 or args.f3 or args.f2:
        ok = (build_q1(out_dir, train, test, rec) if args.q1
              else build_finalist("f3" if args.f3 else "f2", out_dir, train, test, rec))
        rec["runtime_s"] = round(time.perf_counter() - t0, 1)
        rec["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
        print(json.dumps(rec, indent=2))
        print("ALL CHECKS PASS" if ok else "CHECK FAILURE")
        return 0 if ok else 1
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
