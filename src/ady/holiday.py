"""Holiday daytype schemes for B3 (H15). Calendar-only, deterministic, no test information.

- "base": calendar.calendar_table().daytype (the champion's labels).
- "half": `long_mid` days are split by relative block position rel = block_pos / (block_len - 1):
  rel < 0.5 -> "long_mid_h1" (exodus half), else "long_mid_h2" (return half). Other labels unchanged.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from ady.calendar import calendar_table

SCHEMES = ("base", "half")


@lru_cache(maxsize=None)
def daytypes(scheme: str = "base") -> pd.Series:
    assert scheme in SCHEMES, scheme
    cal = calendar_table()
    d = cal.daytype.copy()
    if scheme == "half":
        mid = d == "long_mid"
        rel = cal.block_pos / (cal.block_len - 1).where(cal.block_len > 1)
        d[mid] = np.where(rel[mid] < 0.5, "long_mid_h1", "long_mid_h2")
    return d
