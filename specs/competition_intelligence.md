# Competition Intelligence: ADY Train Occupancy Forecasting

Source: `~/INFO_datarace.md`, which Toghrul copied from the competition page on 2026-11-15 (https://www.datarace.ai/az/competitions/f0a65239-6770-4417-822f-5933fa173288). The original is in Azerbaijani, and the translations here are mine. Re-check this file against the live page before the final submission selection.

Tags: **CONFIRMED** means the published page says it explicitly. **INFERRED** means my technical reading of it. **UNKNOWN** means it needs verification.

## 1. Task and target

| Item | Value | Tag |
|---|---|---|
| Unit of prediction | one row = (train_n, trip_date, adjacent-station segment) | CONFIRMED |
| Target | `occupancy` = tickets covering the segment / `capacity` | CONFIRMED |
| Counted tickets | full and child tickets. Refunded tickets and free child tickets (no seat) are not counted | CONFIRMED |
| Zero | a segment with no tickets sold has occupancy 0 | CONFIRMED |
| Scale | ≥ 0 with no upper bound. Values above 1 happen when ADY adds cars | CONFIRMED |
| Integer structure | passengers = round(occupancy × capacity), so the target lies on a grid of 1/capacity | CONFIRMED |
| `capacity` | median seats offered per trip of that train **during the training period**. Constant per train_n (e.g. 270 for 731–734) | CONFIRMED |
| Actual seats offered per trip | not provided, because it is decided after sales | CONFIRMED |
| Forecast origin | act as if today is 2026-03-01. Horizon is 2026-03-01 … 2026-06-30 (1–122 days ahead) | CONFIRMED |
| Training history | 2024-01-01 … 2026-02-28 | CONFIRMED |

## 2. Data structure

- `train.csv`: 3,353 trips, 38,247 rows. `test.csv`: 807 trips, 8,014 rows, same columns minus `occupancy`. `sample_submission.csv`: `id,occupancy`, filled with 0.5. CONFIRMED.
- Columns: `id` (= `train_n_tripdate_fromid_toid`), `train_n`, `trip_date`, `departure_time` (HH:MM, **taken from the latest ticket sold**), `route` (same name for both directions), `direction`, `segment_order` (1 = first), `n_segments`, `from/to_station_id`, `from/to_station_name`, `capacity`, `occupancy`. CONFIRMED.
- A given `train_n` always means the same route and direction. CONFIRMED.
- Cancelled trips were removed from both sets, and every test trip actually ran. CONFIRMED.
- **The test file reveals the realised schedule:** which trains ran on which dates. INFERRED. See ambiguity A4.

### Regime changes (all CONFIRMED)

| Date | Change | Modelling consequence (INFERRED) |
|---|---|---|
| until 2024-06-14 | trains ran mostly at weekends | H1 2024 is a different regime, so Mar–Jun 2024 is a weak seasonal analog |
| 2024-06-14 | daily service begins | the only full Mar–Jun analog is 2025 |
| 2025-04 … 2025-11 | 709/710 (Bakı–Qəbələ, weekends and holidays) ran with fewer local-made cars | occupancy against a fixed capacity is distorted in that window. Regime flag needed |
| 2025-06-15 | 731–734 extended from Ağstafa to Qazax. Earlier trips have 12 segments, with no Ağstafa–Qazax segment, and 731/733 start at segment_order 2 | `segment_order` is not comparable across the break. Key segments by station pair |
| 2026-01-12 | Gəncə–Qəbələ–Gəncə route opens | about 7 weeks of history and no seasonal analog. Needs pooling or priors |
| train only | 71–74 (Bakı–Ağstafa) and holiday trains 735/736 are added on high-demand days. They appear **only in train** | they absorb demand on peak days in training. See ambiguity A3 |

## 3. Metric (CONFIRMED, implemented in `src/ady/metric.py`)

score = sqrt( Σ wᵢ (yᵢ − ŷᵢ)² / Σ wᵢ ), with wᵢ = 1 / n_segments. Lower is better.

- Every trip weighs 1 in total, so the metric is a **trip-weighted** RMSE. Long routes don't dominate.
- Official example: A has 2 segments (y = 1, ŷ = 0) and B has 1 segment (y = ŷ = 1), giving √0.5 ≈ 0.7071. This is a unit test.
- Predictions below 0 are scored as 0 (CONFIRMED). Clip at 0 ourselves anyway.
- RMSE is minimised by the conditional mean. Don't round to the 1/capacity grid, since rounding adds error.
- Public LB covers trips from 2026-03-01 to 04-15 ("≈35% of the test data"). Private covers 04-16 to 06-30 (≈65%). CONFIRMED. **The private set is the longer-horizon part (46–122 days ahead).**

## 4. Submission

- CSV with header `id,occupancy` in that order, each test id exactly once, numeric only (no blank, NaN or text). CONFIRMED.
- Daily submission limit: "set by limits announced on the competition page". The number is not in the captured text. **UNKNOWN.**
- Of submissions with equal scores, the earliest one counts. CONFIRMED.
- You may select 2 final submissions. If you select none, the platform takes the 2 best public submissions and ranks you by the better private score of those two. CONFIRMED.

## 5. Rules: eligibility, compute, data, AI

| Rule | Tag |
|---|---|
| Prizes go only to citizens of the Republic of Azerbaijan. One account per person. **Participation is strictly individual.** | CONFIRMED |
| MSİM and ADY staff, and anyone involved in preparing the data or the code review, are ineligible | CONFIRMED |
| Neural models are optional. Rule-based, statistical and classical ML methods are explicitly welcome | CONFIRMED |
| At most 12B parameters in total (ensembles are summed, quantized models count at their original size) | CONFIRMED |
| Inference RAM ≤ 16 GB. Training and inference must run on CPU or one GPU with ≤ 16 GB (reference: T4) | CONFIRMED |
| Hybrids and ensembles are allowed | CONFIRMED |
| Predictions must come directly from the participant's own original model and source code | CONFIRMED |
| **Reproducibility:** fix every seed. A clean rerun must reproduce the private score within **0.002** | CONFIRMED |
| Nothing known after 2026-03-01 may be used (news, weather, ADY reports, social media, ticket-site data…) | CONFIRMED |
| External data is allowed if it is free, publicly open and **published before 2026-03-01** (official holiday and working-day calendars, school holidays, pre-announced events) | CONFIRMED |
| **Using the test set for training is banned. Correcting predictions by hand is banned** | CONFIRMED |
| Pre-trained models and libraries published before the competition start are allowed | CONFIRMED |
| LLMs may not produce predictions. A local, open-weight LLM with a training cutoff before 2026-03-01 may generate features, at temperature 0 or with a fixed seed, and the prompts, model name and version must be shipped | CONFIRMED |
| Every library and model needs a licence that permits **commercial use**, and all of them must be declared | CONFIRMED |
| No paid cloud services, commercial APIs or credit-card trials in **inference** code (they are allowed for training) | CONFIRMED |
| The dataset may be used only for this competition. No sharing with persons outside it, no uploading to GitHub, Kaggle or HF, and every copy must be deleted afterwards | CONFIRMED |
| Top solutions (mainly the top 10) get a code review. Code must be supplied within **48 h** of the email, with docs, dependencies, environment, runtime, external data and pre-trained models | CONFIRMED |
| Winners transfer exclusive, perpetual, free usage rights of the solution to MSİM and ADY. KYC within 14 days | CONFIRMED |
| "External help" (*kənar kömək*) leads to disqualification and a 6-month ban | CONFIRMED wording, **scope UNKNOWN** |

Licence note (INFERRED, check each at install time): numpy, pandas and scikit-learn (BSD), LightGBM (MIT), CatBoost (Apache-2.0), XGBoost (Apache-2.0) and `holidays` (MIT) all permit commercial use.

## 6. Discussions

**Update 2026-11-15:** organizer replies were recovered from Toghrul's screenshots. The full text is in `specs/ADY_AGENT_HANDOFF_v3.md` §2, which is authoritative for these:
- **D1 (resolves A2), CONFIRMED.** Rules written in code are allowed as part of the model if they are general and grounded in the data. Hand edits to specific test rows, for example to improve the leaderboard, stay banned even when written in code. Blend weights must not be fitted from public-LB score deltas.
- **D2 (resolves A4, negatively), CONFIRMED.** A test row's features may come only from its own columns, the training data, and external information published before 2026-03-01. **Nothing derived from other test rows**: no per-date train counts, no opposite-direction presence, no test-distribution encoding.
- **D3 (A1): USER-CONFIRMED ORGANIZER CLARIFICATION (2026-11-20).** Toghrul reports that the organizer told him directly, in a private conversation on 2026-11-20, that AI-assisted development is permitted provided AI involvement is not excessively conspicuous. Source: Toghrul's message, not a public or written organizer statement. Keep a screenshot of that conversation for the code review. The AI-use thread itself still has 0 public replies.
- **D4.** Up to 2 final selections is CONFIRMED. The daily limit is still UNKNOWN.

The original title-only table follows.

| Thread | Author | Replies | Why it matters |
|---|---|---|---|
| "Skor müqayisəsinə görə düzəliş" (score-comparison correction) | rzahasanzada | 0 | may concern a scoring or LB fix |
| **"Süni intellektdən istifadə" (use of AI)**, 12 votes | Nabieff | **0, unanswered** | decides whether AI coding assistants count as "external help" (A1) |
| **"Kodda yazılan qaydalar da 'əl ilə düzəliş' sayılır?"** (do rules written in code count as manual correction?) | olaflaitinen | 2, including datarace.ai | decides whether coded post-processing such as holiday multipliers or clipping is allowed (A2) |
| "test.csv dəqiqləşdirmə" (test.csv clarification) | ElnurM | 1, datarace.ai | possibly A3 or A4 |
| "test dataset ilə bağlı sual" (question about the test dataset) | ElnurM | 1, datarace.ai | possibly A4 |

## 7. Leaderboard snapshot (2026-11-15 capture)

296 participants. The capture shows only ranks 141–146: 0.13368, 0.14004, 0.14004, 0.14515, 0.14691 and 0.33804 (the last looks like the 0.5 sample). **The top of the board is missing**, so the gap a top-3 finish requires is UNKNOWN. With about 280 public trips whose segment errors correlate within a trip, public-score differences under about 0.005 are probably noise (INFERRED, to be measured by bootstrap on backtests).

## 8. Critical ambiguities, ranked by consequence

| # | Ambiguity | Why it matters | Resolution |
|---|---|---|---|
| A1 | Does AI-assisted coding (Claude Code, Codex) count as "external help", given "individual participation" and "own original model and source code"? The rules regulate LLMs only inside the prediction pipeline | it could disqualify a top finish at code review | read or ask in the "Süni intellektdən istifadə" thread, or email the organisers. **Toghrul's decision** |
| A2 | **RESOLVED by D1:** general, data-grounded rules written in code are allowed; test-specific or LB-driven ones are not | | |
| A3 | Did the extra trains 71–74 and 735/736 not run in Mar–Jun 2026, or did they run and get excluded from test? | on peak days in training, extras absorbed demand. If none ran in 2026, regular trains on peak days should run fuller than history suggests | the ElnurM threads, or the organisers |
| A4 | **RESOLVED by D2: no.** Only the row's own columns are allowed (its train_n, date and departure_time are fine). Nothing may be aggregated over other test rows | | |
| A5 | `departure_time` comes from the latest ticket sold, so it may encode schedule changes made after 2026-03-01 | a small leak risk | treat it as a schedule category, not a fine-grained signal |
| A6 | Can we privately send raw rows to an AI coding service (here, the account owner's Claude account)? The licence bans sharing "with persons outside the competition" | confidentiality | **operating rule:** agents read schemas and aggregates from local scripts. No raw row dumps into prompts |
| A7 | What is the daily submission limit? | it sets the LB budget | check the competition page |
| A8 | **RESOLVED 2026-11-16 (calendar v2, see `reports/calendar_v2.md`). Previously mostly resolved:** verified 2024–2026 calendars are encoded in `src/ady/calendar.py` (sources in v3 §4). Still open: weekend-transfer days for fixed holidays that fall on a weekend (e.g. 2026-03-08 is a Sunday and 2026-05-09 a Saturday), which aren't encoded unless verified | holiday features | check the sosial.gov.az 2026 calendar for Mar 9 and May 11 |
| A9 | Is `capacity` "median during the training period" a single median over 2024–2026, so that it stays fixed for a train whose consist changed (709/710)? | it sets the occupancy level for regime flags | inspect per-train occupancy distributions once data is available |

## 9. Implications for modelling (INFERRED, to be tested)

1. **Variance is mostly trip-level.** Segment occupancies within a trip share one demand level, so error ≈ trip-level error + profile error. Decompose: ŷ_seg = L̂(trip) × P̂(segment | train_n, station pair, calendar). The trip-weighted metric makes L̂ the main lever.
2. **No short lags.** The horizon is 1–122 days and the private set is 46–122 days. Every history feature must be computed as of the forecast cutoff. Use rolling-cutoff training (stacked cutoffs) so the model learns how much to trust recent levels at each horizon.
3. **Calendar dominates the tails.** In 2026, Ramazan bayramı (about Mar 20, unverified) overlaps Novruz (Mar 20–24), so a long merged holiday block falls in the public window. Qurban bayramı (about May 27, unverified) sits next to May 28 Independence Day, inside the private window. Lunar holidays move about 11 days a year, so use days-to and days-from holiday features, not day-of-year.
4. **Direction asymmetry.** Expect outbound from Baku before a holiday and inbound after it. Test this per direction.
5. **Capacity adjustment** decouples demand from occupancy only through the extra cars, and the occupancy denominator stays fixed. Occupancy above 1 is therefore a pure demand signal against a fixed denominator, which is good for us. The extra trains (A3) are the real decoupling channel.
