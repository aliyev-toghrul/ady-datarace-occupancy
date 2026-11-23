"""H16: holiday factors from the daily-service era only. Pre-registered in reports/phase3_h15.md §4.

Usage: uv run python scripts/run_phase3_h16.py  (reuses the H15 runner; appends §5 and one ledger row)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_phase3_h15 as r  # noqa: E402

r.CONFIGS = {"B3_h56": r.H, "H16": r.H | {"hol_daily": True}}
r.HYP = {"H16": "H16"}

if __name__ == "__main__":
    r.main("## 5. H16 results (calendar v2)")
