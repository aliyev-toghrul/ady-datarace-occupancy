"""Deterministic Azerbaijan calendar features from pre-2026-03-01 official sources.

Sources (all published before 2026-03-01; see specs/ADY_AGENT_HANDOFF_v3.md §4):
- 2024 production calendar: https://sosial.gov.az/az/2024-cu-ilin-istehsalat-teqvimi
- 2025: https://sosial.gov.az/faydali/istehsalat-teqvimi/2025-ci-ilin-istehsalat-teqvimi
- 2026 (approved 2025-12-11): https://sosial.gov.az/az/faydali/istehsalat-teqvimi/2026-ci-ilin-istehsalat-teqvimi
Fixed-date Labour Code holidays (Jan 1-2, Jan 20, Mar 8, May 9, May 28, Jun 15, Jun 26, Nov 8, Nov 9,
Dec 31) are included as holidays. Only *verified* rest days are encoded.

CALENDAR VERSIONS (selected by `version`; the default is the current one)
- v1 (Phase 1 .. 2026-11-16, ledger E001-E046): the original encoding. Kept frozen so historical
  ledger rows stay reproducible.
- v2 (2026-11-16, final audit A-1): adds what the three official pages list but v1 missed, each
  checked against the page text (reports/final_audit.md, "A-1 verified"):
    * Jan 20 (Umumxalq hüzn günü) is in every year's "iş günü hesab edilmir" list -> fixed holiday.
    * five-day-week rest days: 2024-11-11; 2025-01-03, 03-10, 06-16, 11-10, 11-11; 2026-03-09, 05-11.
    * election days declared non-working (Labour Code art. 105-1), kept separate from holidays:
      2024-02-07 (Presidential order 2023-12-07), 2025-01-29 (CEC decision 49/238, 2024-11-27).
      2024-12-23 was only a provisional placeholder on the 2024 page and is NOT encoded.
    * working-day override: 2024-01-07 (Sunday) "beşgünlük iş həftəsində 7 yanvar tarixi iş günüdür".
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
CALENDAR_VERSION = "v2"
V2_FIXED_MD = ["01-20"]
V2_COMPENSATORY = {2024: ["11-11"], 2025: ["01-03", "03-10", "06-16", "11-10", "11-11"], 2026: ["03-09", "05-11"]}
V2_ONE_OFF_NONWORK = ["2024-02-07", "2025-01-29"]   # election days: non-working, not holidays
V2_WORKDAYS = ["2024-01-07"]                          # weekend day made a working day


def holiday_dates(version: str = CALENDAR_VERSION) -> pd.DatetimeIndex:
    assert version in ("v1", "v2"), version
    fixed = FIXED_MD + (V2_FIXED_MD if version == "v2" else [])
    out = []
    for y in YEARS:
        comp = COMPENSATORY.get(y, []) + (V2_COMPENSATORY.get(y, []) if version == "v2" else [])
        out += [f"{y}-{md}" for md in fixed]
        out += [f"{y}-{md}" for md in RELIGIOUS.get(y, []) + comp]
    return pd.DatetimeIndex(sorted(set(out)))


def calendar_table(start="2023-12-01", end="2026-07-31", version: str = CALENDAR_VERSION) -> pd.DataFrame:
    """One row per date: non-working flag, block length/position, distance to/from long blocks."""
    d = pd.DataFrame({"date": pd.date_range(start, end, freq="D")})
    hol = set(holiday_dates(version))
    d["holiday"] = d.date.isin(hol)
    d["nonwork"] = d.holiday | (d.date.dt.day_of_week >= 5)
    if version == "v2":  # one-off non-working days, then explicit working-day overrides (applied last)
        d["nonwork"] = (d.nonwork | d.date.isin(pd.DatetimeIndex(V2_ONE_OFF_NONWORK))) & ~d.date.isin(pd.DatetimeIndex(V2_WORKDAYS))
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
