"""Local data loading. Paths are fixed to data/raw (gitignored)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"


def load(split: str) -> pd.DataFrame:
    """Load train/test, parse dates, add trip_id = train_n + trip_date."""
    df = pd.read_csv(RAW / f"{split}.csv", dtype={"id": str, "departure_time": str})
    df["trip_date"] = pd.to_datetime(df["trip_date"], format="%Y-%m-%d")
    df["trip_id"] = df["train_n"].astype(str) + "_" + df["trip_date"].dt.strftime("%Y-%m-%d")
    return df
