# ADY DataRace — Authoritative Agent Handoff & Phase 1 Execution Brief

**Version:** 3.0  
**Prepared:** 2026-11-15 (Asia/Baku)  
**Competition:** ADY – Qatar Doluluğunun Proqnozlaşdırılması  
**URL:** https://www.datarace.ai/az/competitions/f0a65239-6770-4417-822f-5933fa173288  
**Deadline:** 2026-11-30 15:00 Asia/Baku  
**Workspace on user's laptop:** `~/Projects/ady-datarace/`  
**Purpose:** Pass verified competition constraints, newly recovered organizer clarifications, environment context, and the *next executable task* to a local coding agent. Do not restart Phase 0.

> **Read this entire file before executing.** Labels are deliberate: **CONFIRMED** = official competition material/organizer reply or firsthand user terminal screenshot; **RESEARCH-VERIFIED** = external dated source independently checked; **SELF-REPORTED** = previous agent execution summary not independently verified here; **UNKNOWN** = unresolved; **HYPOTHESIS** = modeling idea needing a holdout test. In a contradiction, original organizer rules and newer official organizer replies take priority over conjecture.

---

## 0. IMMEDIATE AGENT INSTRUCTION (copyable mission)

You are continuing an *existing* local competition project. Read `AGENTS.md`, `CLAUDE.md`, `specs/competition_intelligence.md`, `specs/validation_protocol.md`, `reports/handoff.md`, and this document. First inspect repository status and whether a previous shell/training process is still running. **Do not erase or rebuild previous work.** Verify the three CSVs exist under `data/raw/`, audit them locally without revealing raw rows, and move to *Phase 1: baseline + leakage-safe temporal evaluation*. Treat all source facts and restrictions below as binding unless newer authorized organizer guidance supersedes them. Document all outcomes and stop after Phase 1 findings, unless the user expressly asks for Phase 2. Do not make a leaderboard submission or push remote files without permission.

### Mandatory gates, in this order
1. Confirm user has **joined** the competition; screenshots still showed a “Yarışa qoşul” button, which may be a sign of not being logged in/joined. The agent cannot assume enrollment based on downloaded files. Do not block local baselines on this, but flag it to the user before any submission.
2. Verify `train.csv`, `test.csv`, `sample_submission.csv` in `~/Projects/ady-datarace/data/raw/` (user screenshot confirms copies, **but your own filesystem check is required**).
3. Read tests/spec and run `uv run pytest -q` inside the existing repo (run `uv sync` only if needed).
4. Check machine memory and any still-running Python/agent processes, avoiding resource contention.
5. Audit local train/test rows, metric and validation; then run baselines B0–B2 and optional B3 if inexpensive.
6. Report results and update existing handoff/experiment files. Ask for explicit approval before submission or Phase 2.

---

## 1. Core task and dataset — CONFIRMED from competition dataset page

- One record represents one **train departure × adjacent-station segment**.
- `train.csv`: 38,247 rows / 3,353 train departures; dates 2024-01-01 through 2026-02-28.
- `test.csv`: 8,014 rows / 807 departures; dates 2026-03-01 through 2026-06-30. No target.
- `sample_submission.csv`: two columns, **`id,occupancy`**, each `test.id` once, no extras, no duplicates, numeric finite predictions, no NaNs.
- **Reference information cutoff:** all external information must have been publicly known *before 2026-03-01*, even though today is November 2026.
- **Public leaderboard:** departures from March 1–April 15, 2026 (~35% of test rows, temporal subset). **Private leaderboard:** April 16–June 30, 2026 (~65%). The two periods have different forecast horizons and holiday effects.
- `occupancy = segment passenger count / capacity`, where `capacity` is a fixed median standard train capacity rather than the necessarily changing number of actual seats offered on a particular trip.
- **Values above 1 are valid**; occupancy is unbounded above. Do **not** clip to 1. Predictions below 0 are scored as 0; produce nonnegative predictions through a general, reproducible rule where appropriate.
- `departure_time` is a provided input column based on latest sold ticket's scheduled time (can reflect changes in timetable); per organizer, the **row's own** input columns may be used even if time semantics are unusual.
- Train fields include `id`, `train_n`, `trip_date`, `departure_time`, `route`, `direction`, `segment_order`, `n_segments`, `from_station_id`, `from_station_name`, `to_station_id`, `to_station_name`, `capacity`, target `occupancy` in train only.

### Official evaluation formula — CONFIRMED

```
w_i = 1 / n_segments_i
WRMSE = sqrt(sum_i w_i * (y_i - pred_i)^2 / sum_i w_i)
```

Each trip should have total weight 1 when its segment count matches actual rows. Unit test the organizer example: `sqrt(0.5) ~= 0.70710678`.

### Important service regimes — CONFIRMED

- Before June 14, 2024, trains operated primarily on weekends; daily service began then. Beware sampling/regime shift.
- Gəncə–Qəbələ–Gəncə began January 12, 2026; short history and possible new-route generalization problem.
- Train numbers 71–74 (Bakı–Ağstafa) and 735–736 are high-demand extra services present in **train only**; do not invent 2026 schedules for them.
- Train numbers 731–734 were extended to Qazax on June 15, 2025, changing segment composition; some old segment numbering starts at 2.
- Train numbers 709–710 (Bakı–Qəbələ) run on planned weekends/holidays; they used smaller domestic trainsets during April–November 2025.
- Cancelled trips were removed from both train and test. Train-level service-presence is a selection effect, not grounds to inspect other test rows.

---

## 2. Organizer discussion clarifications — NEWLY RECOVERED, BINDING

These are derived from screenshots of the *official organizer account `datarace.ai`* supplied on November 15, 2026. They were missing from the original copied `INFO_datarace.md`.

### D1: Are code-implemented general corrections allowed? — OFFICIAL ANSWER: YES, WITH CONDITIONS
**Thread:** “Kodda yazılan qaydalar da ‘əl ilə düzəliş’ sayılır?” (two comments).

Organizer's Azerbaijani clarification (faithful short rendering):
> Kodda yazılan qaydalar modelin bir hissəsi kimi icazəlidir, bir şərtlə ki, ümumi xarakter daşısın və data ilə əsaslandırılsın. Əl ilə düzəliş qadağası müəyyən test sətirləri üçün proqnozların əl ilə dəyişdirilməsinə aiddir, məsələn liderlər cədvəlində nəticəni yaxşılaşdırmaq üçün. Bu cür dəyişikliklərin kodda yazılması onları icazəli etmir.

**Operational interpretation:**
- Permitted: globally defined, data-grounded, automatically reproducible rules evaluated on *training folds* (e.g. a generally applicable nonnegativity transform, statistically justified holiday feature/learned correction).
- Forbidden: manual or hardcoded adjustments for particular test IDs/dates/trains learned from leaderboard feedback. Simply expressing that adjustment in Python does **not** make it legal.
- A thread asking whether cross-submission score comparisons could tune a shared blending coefficient has **zero organizer replies** in the screenshot. Do not assume permission to fit blending weights from public leaderboard score deltas. Fit blending on OOF/validation predictions only.

### D2: Can a test row look at other test rows? — OFFICIAL ANSWER: NO
**Threads:** “test.csv dəqiqləşdirmə” and “test dataset ilə bağlı sual”; both have organizer responses.

Organizer says that features for each test row can be calculated **only from**:
1. The columns of that exact test row (`train_n`, `trip_date`, `departure_time`, etc.).
2. Training data.
3. External information publicly released before 2026-03-01 (e.g. holiday calendars).

**Explicitly forbidden examples:**
- `trains_running_on_date` built by counting **other rows in test.csv**;
- `opposite_direction_train_running_today` from another test row;
- any feature looking up *different* test records, even without targets;
- pseudo-labeling/learning/encoding/scaling using test distribution.

**Allowed distinction:** Learn recurring timetables/service behavior from **train only**, then apply a function of the *current* test row. A self-row `trip_date` holiday indicator and `train_n` history from train are allowed. Do not use `groupby` over test rows to create any feature.

### D3: Can Claude/ChatGPT/Codex help write/debug code? — OFFICIAL ANSWER: NOT YET PROVIDED
**Thread:** “Süni intellektdən istifadə”; asks specifically about ChatGPT/Codex for planning, common coding, debugging, explanation without transmitting dataset rows and without LLM inference/feature creation. Screenshot shows **0 replies**.

**Risk policy:** Competition requires strictly individual participation and an original model/source code. The question of external coding assistants is unresolved. Do not mark the risk “cleared”, do not claim explicit permission, do not share competition data with external individuals/AI services, and ensure the owner understands/independently reviews every model/code change. If explicit written organizer guidance arrives, update this document. Do not conflate “LLMs banned in prediction pipeline” with “AI-assisted coding expressly approved”.

### D4: Submission counts — ONE VERIFIED FACT, ONE UNKNOWN
- **CONFIRMED:** Competitors may choose **up to two final submissions** for hidden/private scoring; with no selection, platform chooses best two public-scored submissions automatically.
- **UNKNOWN:** The *per-day submission/upload limit*. Competition rules say it is shown on the competition page; a screenshot saying “choose two final submissions” **does not prove** two per day. Do not auto-assume a 2/day quota.
- **UNKNOWN:** Whether user's competition registration is active (some screenshots show “Yarışa qoşul” button). Have user confirm before submission.

---

## 3. Legal, technical, and data constraints — CONFIRMED rules

1. **Individual-only participation**, one participant account, eligibility tied to Azerbaijan citizenship; top submissions are code-reviewed.
2. Predictions must be the direct output of user's original source code/model. Source must be documented and reproducible.
3. **Model parameter limit:** <= 12 billion total, counting ensemble constituents; quantized models count original parameter size. Likely irrelevant for GBDT but still document.
4. **Inference RAM:** <= 16 GB, train/inference runnable on CPU or single <=16GB GPU (T4 reference). Optimize for user's actual laptop, below this formal maximum.
5. **No direct LLM occupancy prediction.** If an LLM participates in **feature generation inside model pipeline**, it must be local, open-weight, documented model-card data cutoff before March 1, 2026, deterministic, and fully reproducible with prompts/model information. **Default: use no LLM in the inference/feature pipeline**.
6. All third-party libraries/models require commercial-use-compatible licenses; declare external datasets, models, versions and licensing.
7. Training-stage cloud services may be permitted under specific rules, **but raw dataset dissemination/upload restrictions still apply**, and inference cannot require paid commercial APIs, payment-card services or trials. Default to fully local CPU execution.
8. **NO external post-2026-02-28 event data**, realized 2026 travel counts, actual 2026 weather, or later ADY announcements, even if those facts are visible today.
9. No test-based model training, pseudo-labeling, or feature construction from other test records.
10. Keep raw dataset and derived row-level data local; never commit/push to GitHub, Kaggle, HF or third-party service. Add `data/`, predictions and possible identifying report files to `.gitignore`; avoid printing raw rows to remote LLM context. Prefer aggregates (without leaking individual records).
11. Ensure identical deterministic pipeline on clean rerun. Organizer requires private score discrepancy <=0.002 on independent reproducibility check; **this is NOT a model-promotion threshold**.
12. Top ~10 may be audited; reply to code request within 48h, provide dependencies, runtime/environment, datasets and models. Keep email monitored during audit window.
13. For submission, exactly `id,occupancy`, no NaN/inf, all 8,014 test IDs exactly once, no negatives (if model emits negative use globally justified reproducible floor at zero), no upper cap at 1. Keep the prediction generated solely by the pipeline.

---

## 4. Verified, cutoff-compliant calendar knowledge — RESEARCH-VERIFIED

The following **official calendars were published before 2026-03-01**, and may be used to create *deterministic date features* after local source documentation.

### 2024 (published Dec 15, 2023)
- Novruz: March 20–24; five-day-week compensatory rest March 25–26.
- Ramadan: April 10–11.
- Eid al-Adha: June 16–17; additional rest June 18–19 (and June 15 is national holiday).
- 2024 New Year: Jan 1–2; additional five-day-week rest Jan 3–5.
- Source: https://sosial.gov.az/az/2024-cu-ilin-istehsalat-teqvimi

### 2025 (published Dec 2024)
- Novruz: March 20–24; five-day-week additional rest March 25–26.
- Ramadan: **March 30–31**, not March 31–April 1; April 1 is compensatory rest.
- Eid al-Adha: June 6–7; June 9 compensatory rest.
- Source: https://sosial.gov.az/faydali/istehsalat-teqvimi/2025-ci-ilin-istehsalat-teqvimi

### 2026 (official calendar approved Dec 11, 2025)
- Novruz: March 20–24; Ramadan: March 20–21 (overlap).
- Five-day-week additional March rest: **March 25, 26, 27, 30**. March 28–29 are normal weekend days; combined March 20–30 forms an **11-calendar-day nonworking block** on the standard five-day calendar.
- Eid al-Adha: May 27–28; Independence Day May 28; compensatory day May 29; weekend May 30–31.
- Sources: https://sosial.gov.az/az/faydali/istehsalat-teqvimi/2026-ci-ilin-istehsalat-teqvimi and https://sosial.gov.az/az/media/xeberler/2026-ci-il-ucun-is-vaxti-normasi-ve-istehsalat-teqvimi-tesdiq-edilib-8777

### Schools (pre-cutoff policy; lower priority than official holidays)
- Standard school breaks: Nov 16–20, Jan 27–31, primary school May 1–5; classes end June 14, with variation by applicable law/policy.
- Pre-cutoff source: https://edu.gov.az/az/esas-senedler/9630
- No universal university semester-break date established: **do not hardcode a universal student migration index** based on a generative model's guess.

### Historical ADY extra services (supportive research context, NOT target labels)
- March 5, 2024 article: 10 additional Bakı–Qəbələ Novruz services, announced before travel dates: https://apa.az/infrastruktur/novruz-bayraminda-baki-qebele-qatarlari-her-gun-hereket-edecek-826493
- March 20, 2024 article: 9 additional Bakı–Ağstafa services: https://apa.az/infrastruktur/baki-agstafa-marsrutu-uzre-elave-9-qatar-reysi-teyin-edilib-830695
- These show ADY supply responses to demand; they **do not prove numeric occupancy multipliers** and must not be mapped onto 2026 without pre-cutoff information.

### Explicit REJECT / HYPOTHESIS separation
- **REJECT:** Gemini-generated numeric `Rate=1–5/5+`, `x1.5–2` passenger multipliers, 40–60% road-speed slowdown, “always extra trains if 4+ holidays”, unsupported claims of near-100% occupancy. These are not measured data.
- **HYPOTHESIS:** Date-to-holiday; weekend/holiday block; `direction × pre/post-holiday`; post-extension route effects; historical train frequency, partial pooling; trip-level demand × segment shape. Evaluate only through leakage-safe local CV, never manually force effects into test predictions.

---

## 5. Local environment and repository status — USER SCREENSHOT / AGENT SELF-REPORT

### Local hardware, screenshot dated Nov 15
- Arch Linux x86_64, Fish shell, Hyprland.
- Intel Core i7-4510U (2 cores / 4 threads); ~7.65 GiB total RAM with ~6.43 GiB reported used at screenshot time. **Check current `free -h` and `MemAvailable`; Linux cache is reclaimable**.
- NVIDIA GeForce 840M and Intel integrated graphics; default to CPU, modest parallelism. Dataset is small enough for tabular CPU baselines; don't allocate GPU tasks by default.
- Keep peak memory and number of jobs small. Use `n_jobs=2` / `num_threads=2` as a starting point and measure.

### Existing project from previous agent — SELF-REPORTED, VERIFY
- `~/Projects/ady-datarace/`, local Git commit `e55a58c`.
- Existing `specs/competition_intelligence.md`, `specs/validation_protocol.md`.
- Existing `src/ady/metric.py`, `src/ady/submission.py`; previous agent said **8 tests passed**.
- `AGENTS.md`, `CLAUDE.md`, `research/hypotheses.md`, `experiments/ledger.csv`, `reports/handoff.md`.
- Three CSVs now shown in local `~/Projects/ady-datarace/data/raw/`: ~4.5 MB train, 877 KB test, 215 KB sample. **Check they are intact; do not silently copy duplicates or overwrite.**
- The agent mentioned a still-running shell; check process state and don't spawn redundant training loops.
- User has already passed an earlier prompt. This document **supersedes prior contradictory instructions only where supported by newer organizer answers**; preserve completed work.

---

## 6. Validation and modeling protocol — EXISTING PROPOSAL, NOT ORGANIZER RULE

The prior agent proposed:
- **F1:** train through Feb 28, 2025; validation Mar–Jun 2025. Closest seasonal analog, but missing some newer route regimes.
- **F2:** train through Oct 31, 2025; validation Nov 2025–Feb 2026. Tests more recent route regime; not same holidays as target.
- Proposed primary score = `0.6*F1 + 0.4*F2`. **This weighting is arbitrary until justified**; do not treat as mandated.
- **Suggested F3:** train through Jun 30, 2025; validation Jul–Oct 2025. Adds post-extension behavior. Evaluate feasibility and keep folds that mirror four-month horizons.
- Do **not** impose the contest's 0.002 *reproducibility* tolerance as automatic 0.002 challenger rejection threshold.
- Evaluate on official WRMSE, report public-like early horizon vs private-like late horizon *within each fold*; stratify by route, direction, weekday, holiday windows, and recently launched / extended trains.
- Bootstrap at **trip level**, not independent segment level, to reflect within-trip correlation when estimating uncertainty.
- Histories at cutoff must strictly precede that cutoff. A 4-month validation horizon cannot use truth from earlier weeks *inside the validation horizon* to compute later lag features; that would be future leakage at competition inference time.

### Minimal baseline ladder
- **B0:** global train-only weighted mean.
- **B1:** shrunk/hierarchical historical means by train/direction/segment (fall back gracefully on cold-start).
- **B2:** recency + seasonal patterns, with *as-of-cutoff* features.
- **B3 (optional):** trip-level demand level × segment profile, only after B0–B2 work and can be compared fairly.
- **Next phase only:** LightGBM then CatBoost, targeted holiday features, OOF blend. No expensive sweeps or neural net detours until baselines and validation quality gates are met.

### Strict implementation requirements
- Keep feature engineering same between OOF validation and final test; no special-case test fixes.
- General nonnegative output behavior may be hardcoded if universal, documented, and evaluated on CV; do not clip predictions to 1.
- `capacity` is standardized per train, not actual offered seats per trip. If modeling passenger count as a secondary target (`round(occupancy*capacity)`), always compare on official occupancy WRMSE; avoid claiming passenger RMSE equals competition score.
- Date-based holiday features can use `trip_date` on the current test row and pre-cutoff official calendar.
- **Do not compute anything from sibling test rows**, including date-level counts or opposing-direction service.

---

## 7. Immediate Phase 1 deliverables — STOP AFTER THIS

1. `reports/data_audit.md` with aggregate diagnostics: shapes, schema, nulls, duplicate IDs, date range, target range including >1, train-only/test-only train IDs, capacity consistency, segment counts and route regime changes. No raw rows in remote LLM context.
2. Verify exactly official Weighted RMSE and submission validation; run and report existing and new tests.
3. Propose/finalize a justified validation scheme without arbitrary 0.6/0.4 claims. Note limitations and show early vs late horizon scores.
4. Train and report B0, B1, B2 (and B3 if cheap); provide per-fold score table, runtime, peak RAM and short diagnoses.
5. Store actual experiments in `experiments/ledger.csv`; include feature availability/leakage checks and deterministic seeds.
6. Update `reports/current_state.md`, `research/findings.md`, `reports/handoff.md` (where appropriate) and summarize next three hypothesis-driven experiments. Preserve Companion continuity if established.
7. **Stop** and ask for user decision before any first submission, large HPO run, or Phase 2. Daily submission limit and AI coding-assistance policy remain unconfirmed.

### Definition of done
A local, reproducible, leakage-safe, weighted-RMSE-scored baseline + proper data audit + clear next action. **Do not call a baseline 'winning', 'Top 3' or 'validated against the private leaderboard'.**

---

## 8. Final instruction to the agent

Continue implementation **now** from the existing repository and actual CSVs, subject to the above restrictions. Use your local shell tools. Do not ask the user to re-download files shown to exist unless an actual filesystem check fails. Do not re-run Phase 0 research. Do not redesign the entire harness, launch a multi-agent swarm, or produce a superficial plan in place of actual local baseline scores. On completion report: commands executed, tests, observed aggregate data facts, per-fold baseline WRMSE, errors/uncertainties, and the next three actions. Do not submit without explicit approval.

