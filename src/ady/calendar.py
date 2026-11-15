"""Deterministic Azerbaijan calendar features from pre-2026-03-01 official sources.

Sources (all published before 2026-03-01; see specs/ADY_AGENT_HANDOFF_v3.md §4):
- 2024 production calendar: https://sosial.gov.az/az/2024-cu-ilin-istehsalat-teqvimi
- 2025: https://sosial.gov.az/faydali/istehsalat-teqvimi/2025-ci-ilin-istehsalat-teqvimi
- 2026 (approved 2025-12-11): https://sosial.gov.az/az/faydali/istehsalat-teqvimi/2026-ci-ilin-istehsalat-teqvimi
Fixed-date Labour Code holidays (Jan 1-2, Mar 8, May 9, May 28, Jun 15, Jun 26, Nov 8, Nov 9, Dec 31)
are included as holidays. Their weekend-transfer days are NOT included unless listed in a source above;
see TODO in reports/handoff.md. Only *verified* compensatory days are encoded.
"""

from __future__ import annotations

import pandas as pd

FIXED_MD = ["01-01", "01-02", "03-08", "03-20", "03-21", "03-22", "03-23", "03-24",
            "05-09", "05-28", "06-15", "06-26", "11-08", "11-09", "12-31"]

RELIGIOUS = {  # verified dates
    2024: ["04-10", "04-11", "06-16", "06-17"],
    2025: ["03-30", "03-31", "06-06", "06-07"],
    2026: ["03-20", "03-21", "05-27", "05-28"],
}
COMPENSATORY = {  # verified extra non-working days
    2024: ["01-03", "01-04", "01-05", "03-25", "03-26", "06-18", "06-19"],
    2025: ["03-25", "03-26", "04-01", "06-09"],
    2026: ["03-25", "03-26", "03-27", "03-30", "05-29"],
}
YEARS = (2023, 2024, 2025, 2026)


def holiday_dates() -> pd.DatetimeIndex:
    out = []
    for y in YEARS:
        out += [f"{y}-{md}" for md in FIXED_MD]
        out += [f"{y}-{md}" for md in RELIGIOUS.get(y, []) + COMPENSATORY.get(y, [])]
    return pd.DatetimeIndex(sorted(set(out)))


def calendar_table(start="2023-12-01", end="2026-07-31") -> pd.DataFrame:
    """One row per date: non-working flag, block length/position, distance to/from long blocks."""
    d = pd.DataFrame({"date": pd.date_range(start, end, freq="D")})
    hol = set(holiday_dates())
    d["holiday"] = d.date.isin(hol)
    d["nonwork"] = d.holiday | (d.date.dt.day_of_week >= 5)
    blk = (d.nonwork != d.nonwork.shift()).cumsum()
    d["block_len"] = d.groupby(blk).nonwork.transform("size").where(d.nonwork, 0)
    d["block_pos"] = d.groupby(blk).cumcount().where(d.nonwork, -1)
    long_ = d.nonwork & (d.block_len >= 3)
    starts = d.date[long_ & (d.block_pos == 0)]
    ends = d.date[long_ & (d.block_pos == d.block_len - 1)]
    nxt = pd.Series(starts.values, index=starts.values).reindex(d.date, method="bfill")
    prv = pd.Series(ends.values, index=ends.values).reindex(d.date, method="ffill")
    d["days_to_long"] = (nxt.values - d.date.values) / pd.Timedelta(days=1)
    d["days_from_long"] = (d.date.values - prv.values) / pd.Timedelta(days=1)

    def daytype(r) -> str:
        if r.nonwork and r.block_len >= 3:
            if r.block_pos == 0:
                return "long_first"
            if r.block_pos == r.block_len - 1:
                return "long_last"
            return "long_mid"
        if r.days_to_long in (1, 2):
            return "pre_long"
        if r.days_from_long == 1:
            return "post_long"
        return "normal"

    d["daytype"] = d.apply(daytype, axis=1)
    return d.set_index("date")
