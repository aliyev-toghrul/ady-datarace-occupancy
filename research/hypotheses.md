# Research backlog

Ranked by expected impact × confidence ÷ cost. The impact estimates are priors, not measurements. Move a hypothesis to `findings.md` only with ledger evidence.

| ID | Hypothesis | Mechanism | Impact | Confidence | Cost | Status |
|---|---|---|---|---|---|---|
| H1 | **Level × profile decomposition.** ŷ = L̂(trip) · P̂(segment shape \| train_n, station pair) beats modelling segments directly | segments within a trip share one demand shock, and the metric weighs each trip as 1, so most error sits at trip level. Profiles are stable and cheap to estimate | high | high | low | open |
| H2 | **As-of-cutoff recency level + YoY seasonality** per train_n and day of week is the strongest baseline | demand is persistent, and ridership has grown since daily service began | high | high | low | open (baseline) |
| H3 | **Holiday-window features with direction:** days-to and days-from each holiday, block length, and a flag for outbound from Baku vs inbound | pre-holiday exodus from Baku and post-holiday return. In 2026 Novruz and Ramazan merge into one long block | high on peak days | medium (only 1–2 analog years) | medium | open |
| H4 | **GBM on stacked cutoffs** (LightGBM, then CatBoost) with features as of cutoff + horizon, weighted by 1/n_segments | learns nonlinear calendar × train interactions and shrinkage by horizon | medium-high | medium | medium | open |
| H5 | **Extra-train substitution:** on dates when 71–74 or 735/736 ran, regular-train occupancy is suppressed, so de-bias those training days or flag them | extras absorb peak demand. Depends on ambiguity A3 | medium | low until A3 is resolved | low | blocked on A3 |
| H6 | Regime flags (709/710 reduced consist Apr–Nov 2025, 731–734 pre-Qazax) and pooling for Gəncə–Qəbələ from similar routes | removes level contamination | medium for affected trains | medium | low | open |
| H7 | Shrinking the forecast toward a seasonal baseline as the horizon grows improves F1-priv | GBM extrapolation gets noisier with distance | low-medium | medium | low | open |
| H8 | Test-schedule features (trains running per date and route) | the realised schedule reveals holiday operations | medium | low until A4 is resolved | low | blocked on A4 |
