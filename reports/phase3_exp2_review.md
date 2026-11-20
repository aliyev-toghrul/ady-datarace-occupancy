<!-- Generated output of scripts/diag_h12_review.py, followed by interpretation. Written for the Codex review C2C-001 (2026-11-20). -->
# H12 review diagnostics (retrospective, not validation)

`scripts/diag_h12_review.py` at git `51d3916`. These are frozen H12 configs from `run_phase3_exp2.py`: nothing is tuned and no ledger row is written. Aggregates only.

**v1 reproduction check** vs ledger E041: mean3_warm 0.10425 (E041 0.10425), F4_GQ 0.24994 (E041 0.24990 in report, 0.2499).

## A. Component isolation, calendar v1 (history only, no validation labels)

Δ = B3+H12 − B3 internals. 'non-daily' = 709/710, 71–74, 735/736 and other irregular trains.

| fold        |   daily trains |    glob Δ |   holiday factor max|Δ| |   dow max|Δ| 27/28 |   level max|Δ| 27/28 |   dow max|Δ| other daily |   level max|Δ| other daily |   dow max|Δ| non-daily |   level max|Δ| non-daily |
|:------------|---------------:|----------:|------------------------:|-------------------:|---------------------:|-------------------------:|---------------------------:|-----------------------:|-------------------------:|
| F1          |              4 | -3e-06    |                0.000674 |         nan        |           nan        |                 0.006362 |                   4.5e-05  |                      0 |                 4.2e-05  |
| F3          |              4 | -1.1e-05  |                0.000796 |         nan        |           nan        |                 0.00435  |                   6.4e-05  |                      0 |                 3.5e-05  |
| F2          |              5 |  2.3e-05  |                0.001387 |         nan        |           nan        |                 0.024474 |                   0.000257 |                      0 |                 1.2e-05  |
| F4          |              6 | -2.2e-05  |                0.018103 |           0.472391 |             0.000278 |                 0.002594 |                   3.2e-05  |                      0 |                 2.4e-05  |
| CSR         |              4 | -4e-06    |                0.001577 |         nan        |           nan        |                 0.005431 |                   4e-06    |                      0 |                 2.1e-05  |
| CS-QZ-25-03 |              4 |  7e-05    |                0.000425 |         nan        |           nan        |                 0.029948 |                   0.00016  |                      0 |                 2.9e-05  |
| CS-QZ-25-07 |              4 | -1.8e-05  |                0.002094 |         nan        |           nan        |                 0.008147 |                   6.6e-05  |                      0 |                 0.000104 |
| CS-QZ-25-11 |              4 |  0.000137 |                0.000872 |         nan        |           nan        |                 0.039735 |                   0.000322 |                      0 |                 5e-05    |
| CS-QB-25-03 |              4 | -3e-06    |                0.000674 |         nan        |           nan        |                 0.006362 |                   4.5e-05  |                      0 |                 4.2e-05  |
| CS-QB-25-07 |              4 | -1.1e-05  |                0.000796 |         nan        |           nan        |                 0.00435  |                   6.4e-05  |                      0 |                 3.6e-05  |
| CS-QB-25-11 |              5 |  2.5e-05  |                0.001387 |         nan        |           nan        |                 0.024474 |                   0.000257 |                      0 |                 1.4e-05  |

### Prediction changes vs the B3 reference (labels not used)

| fold        |   B5-global(no pool) vs B3 max|Δ| |   share changed 27/28 |   max|Δ| 27/28 |   share changed other daily |   max|Δ| other daily |   share changed non-daily |   max|Δ| non-daily |
|:------------|----------------------------------:|----------------------:|---------------:|----------------------------:|---------------------:|--------------------------:|-------------------:|
| F1          |                                 0 |                   nan |     nan        |                           1 |             0.006393 |                         1 |            1e-06   |
| F3          |                                 0 |                   nan |     nan        |                           1 |             0.003784 |                         1 |            4e-06   |
| F2          |                                 0 |                     1 |       2.3e-05  |                           1 |             0.005    |                         1 |            1.2e-05 |
| F4          |                                 0 |                     1 |       0.164897 |                           1 |             0.002217 |                         1 |            9e-06   |
| CSR         |                                 0 |                   nan |     nan        |                           1 |             0.004963 |                       nan |          nan       |
| CS-QZ-25-03 |                                 0 |                   nan |     nan        |                           1 |             0.025798 |                       nan |          nan       |
| CS-QZ-25-07 |                                 0 |                   nan |     nan        |                           1 |             0.006933 |                       nan |          nan       |
| CS-QZ-25-11 |                                 0 |                   nan |     nan        |                           1 |             0.033015 |                       nan |          nan       |
| CS-QB-25-03 |                                 0 |                   nan |     nan        |                         nan |           nan        |                         1 |            2e-06   |
| CS-QB-25-07 |                                 0 |                   nan |     nan        |                         nan |           nan        |                         1 |            6e-06   |
| CS-QB-25-11 |                                 0 |                   nan |     nan        |                         nan |           nan        |                         1 |            1.7e-05 |

## B1. F4 per train, calendar v1 (as frozen; F4 already inspected)

| model                | train   | days    |   trips |   wrmse |    bias |   actual |   pred |
|:---------------------|:--------|:--------|--------:|--------:|--------:|---------:|-------:|
| B3_h56               | 27      | weekday |      20 |  0.1773 |  0.1686 |   0.074  | 0.2426 |
| B3_h56               | 27      | Sat     |       4 |  0.3554 |  0.1266 |   0.3976 | 0.5241 |
| B3_h56               | 27      | Sun     |       4 |  0.3073 |  0.0211 |   0.3691 | 0.3902 |
| B3_h56               | 28      | weekday |      20 |  0.2055 |  0.2005 |   0.0637 | 0.2643 |
| B3_h56               | 28      | Sat     |       4 |  0.3661 |  0.0989 |   0.302  | 0.4009 |
| B3_h56               | 28      | Sun     |       4 |  0.4431 | -0.2138 |   0.6581 | 0.4443 |
| B3_h56               | 27+28   | weekday |      40 |  0.1919 |  0.1846 |   0.0689 | 0.2535 |
| B3_h56               | 27+28   | Sat     |       8 |  0.3608 |  0.1127 |   0.3498 | 0.4625 |
| B3_h56               | 27+28   | Sun     |       8 |  0.3813 | -0.0964 |   0.5136 | 0.4172 |
| B3_h56+H12           | 27      | weekday |      20 |  0.1356 |  0.1237 |   0.074  | 0.1977 |
| B3_h56+H12           | 27      | Sat     |       4 |  0.4309 |  0.274  |   0.3976 | 0.6715 |
| B3_h56+H12           | 27      | Sun     |       4 |  0.3408 |  0.1485 |   0.3691 | 0.5176 |
| B3_h56+H12           | 28      | weekday |      20 |  0.1644 |  0.1576 |   0.0637 | 0.2214 |
| B3_h56+H12           | 28      | Sat     |       4 |  0.4345 |  0.2542 |   0.302  | 0.5563 |
| B3_h56+H12           | 28      | Sun     |       4 |  0.396  | -0.0773 |   0.6581 | 0.5808 |
| B3_h56+H12           | 27+28   | weekday |      40 |  0.1507 |  0.1406 |   0.0689 | 0.2095 |
| B3_h56+H12           | 27+28   | Sat     |       8 |  0.4327 |  0.2641 |   0.3498 | 0.6139 |
| B3_h56+H12           | 27+28   | Sun     |       8 |  0.3694 |  0.0356 |   0.5136 | 0.5492 |
| B5_route_m10_r50     | 27      | weekday |      20 |  0.1474 |  0.137  |   0.074  | 0.2109 |
| B5_route_m10_r50     | 27      | Sat     |       4 |  0.337  |  0.0582 |   0.3976 | 0.4557 |
| B5_route_m10_r50     | 27      | Sun     |       4 |  0.308  | -0.0299 |   0.3691 | 0.3392 |
| B5_route_m10_r50     | 28      | weekday |      20 |  0.1698 |  0.1641 |   0.0637 | 0.2278 |
| B5_route_m10_r50     | 28      | Sat     |       4 |  0.3553 |  0.0436 |   0.302  | 0.3456 |
| B5_route_m10_r50     | 28      | Sun     |       4 |  0.4756 | -0.2752 |   0.6581 | 0.383  |
| B5_route_m10_r50     | 27+28   | weekday |      40 |  0.159  |  0.1505 |   0.0689 | 0.2194 |
| B5_route_m10_r50     | 27+28   | Sat     |       8 |  0.3463 |  0.0509 |   0.3498 | 0.4007 |
| B5_route_m10_r50     | 27+28   | Sun     |       8 |  0.4007 | -0.1525 |   0.5136 | 0.3611 |
| B5_route_m10_r50+H12 | 27      | weekday |      20 |  0.1122 |  0.0978 |   0.074  | 0.1718 |
| B5_route_m10_r50+H12 | 27      | Sat     |       4 |  0.3809 |  0.1862 |   0.3976 | 0.5837 |
| B5_route_m10_r50+H12 | 27      | Sun     |       4 |  0.3171 |  0.0808 |   0.3691 | 0.4499 |
| B5_route_m10_r50+H12 | 28      | weekday |      20 |  0.1349 |  0.127  |   0.0637 | 0.1908 |
| B5_route_m10_r50+H12 | 28      | Sat     |       4 |  0.3946 |  0.1774 |   0.302  | 0.4794 |
| B5_route_m10_r50+H12 | 28      | Sun     |       4 |  0.4189 | -0.1576 |   0.6581 | 0.5006 |
| B5_route_m10_r50+H12 | 27+28   | weekday |      40 |  0.1241 |  0.1124 |   0.0689 | 0.1813 |
| B5_route_m10_r50+H12 | 27+28   | Sat     |       8 |  0.3878 |  0.1818 |   0.3498 | 0.5316 |
| B5_route_m10_r50+H12 | 27+28   | Sun     |       8 |  0.3715 | -0.0384 |   0.5136 | 0.4752 |

## Day-of-week factors at the F4 cutoff (v1), trains 27 and 28

|   dow |   27 raw ratio |   27 trips |   27 B3 f |   27 H12 f |   27 own weight |   28 raw ratio |   28 trips |   28 B3 f |   28 H12 f |   28 own weight |   route pooled f |   route trips |
|------:|---------------:|-----------:|----------:|-----------:|----------------:|---------------:|-----------:|----------:|-----------:|----------------:|-----------------:|--------------:|
|     0 |          0.314 |          3 |     0.743 |      0.551 |           0.375 |          0.563 |          3 |     0.836 |      0.645 |           0.375 |            0.694 |             6 |
|     1 |          0.721 |          3 |     0.895 |      0.772 |           0.375 |          0.555 |          3 |     0.833 |      0.71  |           0.375 |            0.802 |             6 |
|     2 |          0.442 |          3 |     0.791 |      0.672 |           0.375 |          0.86  |          3 |     0.947 |      0.828 |           0.375 |            0.81  |             6 |
|     3 |          0.397 |          3 |     0.774 |      0.615 |           0.375 |          0.671 |          3 |     0.877 |      0.718 |           0.375 |            0.746 |             6 |
|     4 |          0.492 |          3 |     0.809 |      0.636 |           0.375 |          0.493 |          3 |     0.81  |      0.637 |           0.375 |            0.723 |             6 |
|     5 |          2.956 |          3 |     1.734 |      2.206 |           0.375 |          1.815 |          3 |     1.306 |      1.778 |           0.375 |            1.756 |             6 |
|     6 |          2.017 |          2 |     1.291 |      1.7   |           0.286 |          2.564 |          2 |     1.447 |      1.856 |           0.286 |            1.573 |             4 |

## B2. F4 per train, calendar v2 (F4 already inspected)

| model                | train   | days    |   trips |   wrmse |    bias |   actual |   pred |
|:---------------------|:--------|:--------|--------:|--------:|--------:|---------:|-------:|
| B3_h56               | 27      | weekday |      20 |  0.1772 |  0.1685 |   0.074  | 0.2425 |
| B3_h56               | 27      | Sat     |       4 |  0.3554 |  0.1263 |   0.3976 | 0.5239 |
| B3_h56               | 27      | Sun     |       4 |  0.3073 |  0.0209 |   0.3691 | 0.39   |
| B3_h56               | 28      | weekday |      20 |  0.2053 |  0.2004 |   0.0637 | 0.2642 |
| B3_h56               | 28      | Sat     |       4 |  0.3661 |  0.0987 |   0.302  | 0.4007 |
| B3_h56               | 28      | Sun     |       4 |  0.4432 | -0.2141 |   0.6581 | 0.4441 |
| B3_h56               | 27+28   | weekday |      40 |  0.1918 |  0.1845 |   0.0689 | 0.2533 |
| B3_h56               | 27+28   | Sat     |       8 |  0.3608 |  0.1125 |   0.3498 | 0.4623 |
| B3_h56               | 27+28   | Sun     |       8 |  0.3814 | -0.0966 |   0.5136 | 0.417  |
| B3_h56+H12           | 27      | weekday |      20 |  0.1355 |  0.1236 |   0.074  | 0.1976 |
| B3_h56+H12           | 27      | Sat     |       4 |  0.4307 |  0.2736 |   0.3976 | 0.6712 |
| B3_h56+H12           | 27      | Sun     |       4 |  0.3407 |  0.1482 |   0.3691 | 0.5173 |
| B3_h56+H12           | 28      | weekday |      20 |  0.1643 |  0.1575 |   0.0637 | 0.2212 |
| B3_h56+H12           | 28      | Sat     |       4 |  0.4344 |  0.254  |   0.302  | 0.556  |
| B3_h56+H12           | 28      | Sun     |       4 |  0.3961 | -0.0776 |   0.6581 | 0.5805 |
| B3_h56+H12           | 27+28   | weekday |      40 |  0.1506 |  0.1405 |   0.0689 | 0.2094 |
| B3_h56+H12           | 27+28   | Sat     |       8 |  0.4325 |  0.2638 |   0.3498 | 0.6136 |
| B3_h56+H12           | 27+28   | Sun     |       8 |  0.3694 |  0.0353 |   0.5136 | 0.5489 |
| B5_route_m10_r50     | 27      | weekday |      20 |  0.1473 |  0.1369 |   0.074  | 0.2109 |
| B5_route_m10_r50     | 27      | Sat     |       4 |  0.337  |  0.058  |   0.3976 | 0.4556 |
| B5_route_m10_r50     | 27      | Sun     |       4 |  0.308  | -0.03   |   0.3691 | 0.3391 |
| B5_route_m10_r50     | 28      | weekday |      20 |  0.1697 |  0.164  |   0.0637 | 0.2277 |
| B5_route_m10_r50     | 28      | Sat     |       4 |  0.3553 |  0.0435 |   0.302  | 0.3455 |
| B5_route_m10_r50     | 28      | Sun     |       4 |  0.4757 | -0.2753 |   0.6581 | 0.3828 |
| B5_route_m10_r50     | 27+28   | weekday |      40 |  0.1589 |  0.1504 |   0.0689 | 0.2193 |
| B5_route_m10_r50     | 27+28   | Sat     |       8 |  0.3463 |  0.0507 |   0.3498 | 0.4005 |
| B5_route_m10_r50     | 27+28   | Sun     |       8 |  0.4007 | -0.1526 |   0.5136 | 0.361  |
| B5_route_m10_r50+H12 | 27      | weekday |      20 |  0.1122 |  0.0978 |   0.074  | 0.1718 |
| B5_route_m10_r50+H12 | 27      | Sat     |       4 |  0.3808 |  0.186  |   0.3976 | 0.5835 |
| B5_route_m10_r50+H12 | 27      | Sun     |       4 |  0.3171 |  0.0806 |   0.3691 | 0.4497 |
| B5_route_m10_r50+H12 | 28      | weekday |      20 |  0.1348 |  0.127  |   0.0637 | 0.1907 |
| B5_route_m10_r50+H12 | 28      | Sat     |       4 |  0.3945 |  0.1772 |   0.302  | 0.4792 |
| B5_route_m10_r50+H12 | 28      | Sun     |       4 |  0.419  | -0.1577 |   0.6581 | 0.5004 |
| B5_route_m10_r50+H12 | 27+28   | weekday |      40 |  0.124  |  0.1124 |   0.0689 | 0.1812 |
| B5_route_m10_r50+H12 | 27+28   | Sat     |       8 |  0.3877 |  0.1816 |   0.3498 | 0.5314 |
| B5_route_m10_r50+H12 | 27+28   | Sun     |       8 |  0.3716 | -0.0386 |   0.5136 | 0.4751 |

## C. All four configs on calendar v2. EXPLORATORY: B3+H12 v2 was not pre-registered

|                      |   F1_all |   F3_all |   F2_all |   F2_warm |   mean3_warm |   F4_all |   F4_27 |   F4_28 |   F4_27+28 |   CSR_all |   CSQZ_pool |   CSQB_pool |
|:---------------------|---------:|---------:|---------:|----------:|-------------:|---------:|--------:|--------:|-----------:|----------:|------------:|------------:|
| B3_h56               |   0.1226 |   0.0908 |   0.1926 |    0.0964 |       0.1033 |   0.1604 |  0.2323 |  0.2781 |     0.2562 |    0.0805 |      0.0789 |      0.2633 |
| B3_h56+H12           |   0.1226 |   0.0908 |   0.1926 |    0.0964 |       0.1033 |   0.1571 |  0.2371 |  0.262  |     0.2498 |    0.0804 |      0.0797 |      0.2633 |
| B5_route_m10_r50     |   0.1223 |   0.0892 |   0.1933 |    0.0982 |       0.1032 |   0.1531 |  0.2128 |  0.2663 |     0.2411 |    0.0805 |      0.0783 |      0.2703 |
| B5_route_m10_r50+H12 |   0.1224 |   0.0892 |   0.1933 |    0.0981 |       0.1032 |   0.1468 |  0.2099 |  0.2456 |     0.2284 |    0.0804 |      0.0792 |      0.2703 |

|                               | F1 warm          | F3 warm          | F2 warm          | F4               | CSR              | CS-QZ-25-03      | CS-QZ-25-07        | CS-QZ-25-11        | CS-QB-25-03        | CS-QB-25-07        | CS-QB-25-11        | F4_27+28         | CS-QZ pooled       |
|:------------------------------|:-----------------|:-----------------|:-----------------|:-----------------|:-----------------|:-----------------|:-------------------|:-------------------|:-------------------|:-------------------|:-------------------|:-----------------|:-------------------|
| B3_h56+H12 − B3_h56 (v2, 95%) | -0.0001..+0.0001 | -0.0001..+0.0001 | -0.0001..+0.0000 | -0.0184..+0.0121 | -0.0002..+0.0001 | -0.0000..+0.0012 | -0.0006..-0.0001 ✓ | +0.0006..+0.0037 ✗ | -0.0000..-0.0000 ✓ | -0.0000..-0.0000 ✓ | -0.0000..-0.0000 ✓ | -0.0358..+0.0238 | +0.0003..+0.0013 ✗ |

Wall 18 s, peak RSS 179 MB, bootstrap seed 0, 2000 resamples.

## Interpretation (Claude, 2026-11-20)

**A. H12 is a coupled intervention, not a factor-only one (P1-01 accepted).**
- `_trip_levels` (`src/ady/route_prior.py:68-84` at `83b38e0`) swaps the day-of-week table. Then:
  - the holiday factor is re-estimated from the H12-deseasonalised ratios (line 81);
  - trip levels are recomputed as `tmean / f` (line 83);
  - those levels feed `glob` and every train's shrunk level `L` (lines 117-136).
- **Pooling applies to every daily-service train, not only 27/28.** That is 4–6 trains per fold, including the core 731–734.
  - Their day-of-week factors move by up to 0.04 (CS-QZ-25-11).
  - That is where the CS-QZ loss comes from.
- **Non-daily trains** (709/710 and the other irregular trains):
  - their factor table is bit-identical, so the existing test is correct;
  - their final predictions still change on every row, by at most 1.7e-5, through `glob` and the holiday factor.
  - The report's "keep B3's factor bit for bit" holds for the table only, not for the predictions.
- **Sizes.** For 27/28 at F4:
  - day-of-week factor |Δ| up to 0.47;
  - holiday factor |Δ| up to 0.018;
  - level |Δ| up to 3e-4.
- So the 27/28 change is mostly the day-of-week factor, with a smaller holiday-factor contribution. That contribution was not separated out, and separating it would mean scoring a new variant on F4 again.
- **The reference path is sound.** B5-global without pooling is bit-identical to B3 on all 11 folds. The comparison has no hidden second pipeline difference.

**B. Per-train view (P1-02 accepted). Descriptive only: 4 weekend trips per train per day type.**
- **Weekday:** H12 lowers the bias for both trains (27: +0.17 → +0.12; 28: +0.20 → +0.16).
- **Saturday:** H12 makes it worse for both trains (27: +0.13 → +0.27; 28: +0.10 → +0.25).
- **Sunday:** it helps 28 (−0.21 → −0.08) and hurts 27 (+0.02 → +0.15).
- **This partly contradicts the earlier mechanism.** `phase3_exp2.md` said route pooling averages away the direction-specific peak, so Saturday got worse. Per train, Saturday gets worse for *both* directions, including 27, whose own Saturday ratio (2.96) is above the route factor (1.76).
- **A better-supported reading:**
  1. The weekday bias shows the level is about 3× too high for both trains (pred ≈ 0.20–0.26 vs actual ≈ 0.07).
  2. H12 raises the weekend multipliers.
  3. So the level error is multiplied into the weekend.
- H13 already found this level/shape coupling: F-28, "with the level biased high, the multiplicative model cannot use a correct weekday/weekend contrast" (`phase3_h13.md`). The per-train table shows it already operating in H12. The direction asymmetry is real in the history ratios (F-26), but on F4 it is visible only in 28-Sunday.

**C. Calendar v2 (P1-04 accepted; exploratory).**
- B3+H12 on v2 was not in the pre-registered v2 set. It is now scored with the frozen config and recorded as ledger E053, tagged EXPLORATORY.
- **Results:** mean3_warm 0.1033, equal to B3. F4 27+28 0.2498 (CI −0.036…+0.024). CS-QZ-25-11 and pooled CS-QZ are significantly worse.
- Same verdict as v1: **not promoted**. It is not fresh evidence, because F4 was already used by H12 and H13.

**CI reading (P1-03 accepted).**
- **On v2, B5+H12 − B5 on F4 27+28 is −0.040…+0.020 at 97.5%.** The H12 increment is not established. The significant B5+H12 − B3 gain is attributable mainly to the B5 route prior: B5 − B3 is −0.031…−0.001.
- **The ✓ marks on CS-QB rows for H12 configs are differences of order 1e-6.** They come from the coupling in A. They are artifacts, not improvements, and should not count in "better/worse" tallies.
- **Neither B5 config is a candidate.** Guardrail losses on F2-warm, CS-QB-25-03 and CS-QB-25-11 have CIs above 0, so B5 and B5+H12 stay rejected regardless of F4.
