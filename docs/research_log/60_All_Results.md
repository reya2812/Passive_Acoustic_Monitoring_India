# 60. PAM India: all results since meeting 2 (tables only)

*Companion to doc 59, the final report. This doc is only results tables, each with its source doc and its pre-registered decision. Explanations are in doc 59 and in the source docs.*

## How to read the numbers

- **cmAP** = mean over species of average precision. Higher is better.
- **95% CIs** come from a bootstrap over recordings (500 resamples, seed 1404).
- **Splits:**
  - val = 7,882 windows;
  - test = 2,756 windows, new recordings from known contributors' sites;
  - **Jharkhand** = 773 windows from an unseen state (`test_region`).
- **NONE** = the same learned fit without the call branch. **L1** = whole clip + call branch. **L3** = L1 + BirdNET.
- **KEEP rule:** the difference ≥ +0.01 with the CI lower bound > 0, on test.
- **Species sets.** Three are used, and they are never mixed within one table:
  - **"341"** = the species Perch knows. Used for Perch vs us (§1).
  - **Set I** = doc 56's species set (all species the system scores). Used for every final-model comparison (§1 last row, §2, §7–§10).
  - **Set W** = the wider set the fit logs use by default. Used for the diagnosis tables in §5–§6, where only differences within a table matter. Set W gives lower absolute numbers: NONE is val 0.533 / test 0.588 on W, against 0.569 / 0.602 on I.

---

## 1. Round 1: meeting-2 work packages (doc 49)

### WP1: the journey table (test, 341 Perch species)

| System | cmAP | Jharkhand | P | R | F1 | Empty-clip false alarms | vs LF-1 [95% CI] |
|---|---|---|---|---|---|---|---|
| Perch alone | 0.581 | 0.418 | 0.78 | 0.31 | 0.44 | 6% | −0.028 [−0.046, +0.001] |
| Head A alone | 0.398 | 0.289 | 0.55 | 0.42 | 0.48 | 27% | −0.211 |
| **LF-1** | **0.609** | 0.422 | 0.79 | 0.49 | **0.61** | 17% | — |
| LF-1 refit (NONE) | 0.614 | 0.426 | 0.77 | 0.50 | 0.61 | 17% | +0.005 [−0.004, +0.015] |
| Left branch, simple mean | 0.611 | 0.417 | 0.77 | 0.46 | 0.57 | 16% | +0.003 |
| **LF-1 + BirdNET (fallback)** | 0.621 | **0.467** | 0.78 | 0.53 | 0.63 | 16% | +0.013 [−0.008, +0.024]; Jharkhand +0.046 [+0.007, +0.068] |
| Human timing, L1 | 0.682 | 0.469 | 0.80 | 0.59 | 0.68 | 17% | **+0.073 [+0.042, +0.093]** |
| Human timing, L3 | 0.681 | **0.498** | 0.79 | 0.58 | 0.67 | 17% | +0.073; Jharkhand +0.076 |
| CRNN, L1 | 0.617 | 0.423 | 0.79 | 0.49 | 0.61 | 15% | +0.008 [−0.014, +0.027] |
| CRNN, L3 | 0.639 | 0.458 | 0.79 | 0.51 | 0.62 | 15% | +0.031 [+0.001, +0.044] |
| YOLO, L1 | 0.609 | 0.415 | 0.78 | 0.48 | 0.59 | 15% | 0.000 |
| YOLO, L3 | 0.635 | 0.451 | 0.79 | 0.50 | 0.62 | 14% | +0.026 [+0.002, +0.035] |

### WP2–WP7

| WP | Test | Result | Decision |
|---|---|---|---|
| WP2 | Learned − best simple ensemble, human timing | +0.028 [+0.010, +0.056] | LEARNABLE NEEDED |
| WP2 | Same, CRNN / YOLO timing | n.s. | SIMPLE IS ENOUGH |
| WP2 (L2) | Extra call slots (2nd/3rd call, count) | human −0.001, CRNN +0.004 | SLOTS ADD NOTHING |
| WP3 | Detector + BirdNET − BirdNET alone, fixed λ | YOLO +0.002, CRNN +0.004, grid +0.016 [−0.001, +0.034] | NOT ESTABLISHED |
| WP5 | PANNs zero-shot detector, val recording-mean recall | 0.22 (test 0.18, Jharkhand 0.47) | STOP |
| WP6 | Frog specialist | No model covers ≥ 3 of our species | — |
| WP6 | PANNs mammal expert on LF-1 + BirdNET, mammals | +0.041 [+0.0003, +0.107]; dog AP 0.22 → 0.47 | KEEP (narrow) |

### WP7: gain vs the share of human calls kept (test − NONE)

| Calls kept | No false alarms | 0.31 false alarms/window | 0.64 false alarms/window |
|---|---|---|---|
| 100% | **+0.063** [+0.038, +0.082] | +0.056 [+0.031, +0.076] | +0.051 [+0.025, +0.072] |
| 70% | +0.052 [+0.028, +0.065] | +0.034 [+0.000, +0.059] | +0.040 [+0.013, +0.052] |
| 50% | +0.027 [+0.012, +0.040] | +0.017 [−0.002, +0.037] | +0.027 [+0.006, +0.041] |
| 30% | +0.013 [−0.002, +0.029] | +0.003 [−0.014, +0.020] | +0.007 [−0.014, +0.017] |

---

## 2. Rounds 2–3: detectors (docs 53, 55)

### Detector quality

| Detector | Val recall | Test recall | Jharkhand recall | Test false/window |
|---|---|---|---|---|
| CRNN (doc 45) | 0.56 | 0.28 | 0.40 | 0.64 |
| YOLO v2 (timing only) | 0.62 | 0.36 | 0.60 | 0.65 |
| **UNION-F1** (YOLO ∪ CRNN, own thresholds; post hoc) | 0.69 | **0.45** | **0.67** | 1.18 |
| UNION-RECALL (pre-registered thresholds) | 0.48 | 0.16 | 0.34 | 0.38 |
| Robust CRNN | — | 0.31 | — | 0.42 |
| BirdNET as a detector | 0.23 (gate STOP) | 0.42 | 0.42 | **0.37** |
| Learned combiner of 4 detectors | 0.66 (gate PROCEED) | 0.43 | 0.55 | 0.45 |
| RT-DETR run A | 0.40 | 0.105 | — | — |
| RT-DETR run B (box recall @0.3; time recall) | 0.49; 0.61 (gate WEAK) | 0.17; 0.32 | 0.41 | — |
| CRNN + Peru external data | 0.53 (gate PROCEED) | 0.44 | 0.45 | — |

### Full system (call branch L1 vs NONE)

| Detector | Test vs NONE [95% CI] | Decision |
|---|---|---|
| UNION-RECALL (pre-registered) | −0.004 [−0.021, +0.010] | STOP |
| UNION-F1 (post hoc) | +0.005 [−0.013, +0.022] | NOT KEPT |
| Robust CRNN | +0.007 [−0.009, +0.027] | NOT KEPT |
| BirdNET detector (post hoc) | −0.004 [−0.019, +0.009] | NOT KEPT |
| Learned combiner | +0.002 [−0.015, +0.016] | NOT KEPT |
| RT-DETR run B | −0.003 [−0.023, +0.012] | STOP |
| CRNN + Peru data | +0.005 [−0.015, +0.021] | NOT KEPT |
| PANNs mammal expert on robust-CRNN L3 (mammals) | +0.043 [−0.003, +0.124] | NOT KEPT (narrow) |

### All L3 systems before the grid (doc 56 §5; Set I and 341)

| Timing from | Detector test recall | **Val** | Test | Test (341) | Jharkhand | F1 |
|---|---|---|---|---|---|---|
| Human timing (best case) | 1.00 | 0.650 | 0.666 | 0.681 | 0.498 | 0.67 |
| **UNION-F1** | 0.45 | **0.623** | 0.624 | 0.637 | 0.481 | 0.62 |
| CRNN | 0.28 | 0.617 | 0.626 | 0.639 | 0.458 | 0.62 |
| Robust CRNN | 0.31 | 0.613 | 0.623 | 0.635 | 0.466 | 0.63 |
| YOLO v2 | 0.24–0.36 | 0.603 | 0.622 | 0.635 | 0.451 | 0.62 |
| Learned combiner | 0.43 | 0.602 | 0.619 | 0.632 | 0.448 | 0.62 |
| BirdNET detector | 0.42 | 0.595 | 0.617 | 0.629 | 0.483 | 0.61 |
| CRNN + Peru | 0.44 | — | 0.623 | 0.635 | 0.467 | 0.61 |
| LF-1 + BirdNET (no call branch) | — | 0.597 | 0.609 | 0.621 | 0.467 | 0.63 |
| LF-1 | — | 0.560 | 0.597 | 0.609 | 0.422 | 0.61 |

UNION-F1 L3 vs LF-1: test (341) +0.028 [+0.000, +0.041]; Jharkhand **+0.059 [+0.013, +0.086]**.

---

## 3. Diagnosis: found vs missed calls (doc 58, tests 1–2; Set W)

### CRNN detector

| Call set (L1) | Val | Test | Jharkhand | Test − NONE [95% CI] |
|---|---|---|---|---|
| NONE | 0.533 | 0.588 | 0.426 | — |
| All human calls | 0.595 | 0.651 | 0.469 | **+0.063 [+0.038, +0.082]** |
| Human calls the CRNN found | 0.555 | 0.580 | 0.430 | −0.008 [−0.029, +0.022] |
| Human calls the CRNN missed | 0.556 | 0.633 | 0.432 | **+0.046 [+0.018, +0.058]** |
| Random human calls, count = found (mean of 5) | 0.556 | 0.601 | 0.423 | +0.013 |
| Random human calls, count = missed (mean of 5) | 0.560 | 0.602 | 0.436 | +0.014 |
| CRNN intervals that hit a call | 0.539 | 0.582 | 0.422 | −0.006 [−0.027, +0.013] |
| All CRNN intervals | 0.550 | 0.591 | 0.423 | +0.003 [−0.019, +0.021] |

| Pre-registered test | Result | Decision |
|---|---|---|
| Found vs random | mean −0.021; 2 of 5 CIs below 0 | NO DIFFERENCE (narrowly) |
| Missed vs random | mean +0.032; 4 of 5 CIs above 0 | **RIGHT CALLS** |
| Boundaries (human found − detector hits) | −0.002 [−0.018, +0.017] | NOT SHOWN |
| False alarms | −0.008 [−0.023, +0.008] | NOT SHOWN |

Boundary error (median): start 10 ms, end 13 ms; length ratio 0.97.

Coverage of test calls:

| Test calls | Windows with ≥ 1 call | (window, species) pairs | Recordings |
|---|---|---|---|
| All human | 1,695 | 2,451 | 133 |
| Found by CRNN | 821 | 1,053 | 77 |
| Random, same count | 1,126 | 1,339 | 124 |
| Missed | 1,381 | 1,774 | 127 |

### UNION-F1 detector

| Call set (L1) | Val | Test | Jharkhand | Test − NONE [95% CI] |
|---|---|---|---|---|
| Found by UNION-F1 | 0.556 | 0.589 | 0.436 | +0.002 [−0.022, +0.033] |
| Missed by UNION-F1 | 0.548 | 0.621 | 0.415 | +0.033 [+0.011, +0.048] |
| Random, count = found (mean of 5) | 0.564 | 0.611 | 0.430 | +0.023 |
| Random, count = missed (mean of 5) | 0.554 | 0.600 | 0.432 | +0.012 |
| UNION-F1 hits | 0.541 | 0.585 | 0.429 | −0.003 |
| All UNION-F1 intervals | 0.559 | 0.593 | 0.434 | +0.005 |

Decisions: found vs random NO DIFFERENCE; missed vs random NO DIFFERENCE; boundaries +0.005 [−0.017, +0.035] NOT SHOWN; false alarms NOT SHOWN.

| Test calls | Found | Missed |
|---|---|---|
| Whole-clip Perch logit for the call's own species (median) | **5.23** | **1.01** |
| Share overlapping another call | 32% | 10% |

### Amendment 1: coverage checks (Set W)

| Detector | Check A: calls outside detector windows − calls inside | Check B: spread one-per-window − random |
|---|---|---|
| CRNN | **+0.039 [+0.009, +0.052] → WINDOWS MATTER** | mean −0.011, 0 of 5 CIs > 0 → NOT SHOWN |
| UNION-F1 | −0.002 [−0.026, +0.020] → NOT SHOWN | mean +0.001 → NOT SHOWN |

---

## 4. Amendment 2: re-selecting detector crops by novelty (doc 58; Set W)

| Set (UNION-F1 intervals) | Val | Test | Jharkhand | Test − NONE [95% CI] | Test intervals |
|---|---|---|---|---|---|
| D_all | 0.559 | 0.593 | 0.434 | +0.005 [−0.013, +0.022] | 5,923 |
| NOVEL 25% | 0.543 | 0.584 | 0.429 | −0.004 | 1,261 |
| NOVEL 50% | 0.554 | 0.598 | 0.427 | +0.010 [−0.010, +0.023] | 2,812 |
| **NOVEL 75% (picked on val)** | 0.558 | 0.593 | 0.436 | +0.005 [−0.013, +0.023] | 4,477 |
| CONF 25% | 0.538 | 0.583 | 0.418 | −0.005 | 1,182 |
| CONF 50% (picked on val) | 0.547 | 0.572 | 0.421 | −0.016 [−0.029, −0.003] | 2,454 |
| CONF 75% | 0.543 | 0.582 | 0.426 | −0.006 | 4,550 |
| RAND 75% (5 seeds) | 0.547–0.555 | 0.584–0.597 | 0.415–0.432 | −0.004 to +0.010 | ~4,440 |

Decisions:
- NOVEL 75% − D_all = +0.001 [−0.008, +0.006] → **NOT KEPT**.
- NOVEL 75% − RAND 75% = mean +0.002, 0 of 5 CIs > 0 → **NOT SHOWN**.

---

## 5. Amendment 3: human-call novelty ceiling (doc 58; Set W)

| Set (human calls, budget = UNION-F1's found share) | Val | Test | Jharkhand | Test − NONE [95% CI] | Test calls |
|---|---|---|---|---|---|
| NONE | 0.533 | 0.588 | 0.426 | — | 0 |
| H_found (UNION-F1's calls) | 0.556 | 0.589 | 0.436 | +0.002 [−0.022, +0.031] | 2,650 |
| R_found (random, mean of 5) | 0.564 | 0.611 | 0.430 | +0.023 | ~3,390 |
| **H_NOVEL (label-free novelty)** | **0.580** | **0.626** | 0.427 | **+0.038 [+0.011, +0.065]** | 3,404 |
| H_ANTI (least novel) | 0.536 | 0.592 | 0.437 | +0.004 [−0.012, +0.012] | 3,514 |
| H_UNSURE (uses labels; not budget-matched) | 0.583 | 0.649 | 0.440 | +0.061 [+0.033, +0.080] | 4,719 |
| H_all | 0.595 | 0.651 | 0.469 | +0.063 [+0.038, +0.082] | 6,226 |

Decision: H_NOVEL − R_found = mean +0.015 (val +0.016), but 0 of 5 CIs are above 0 → **NOT SHOWN**.

---

## 6. Amendment 4: fixed-grid crops (doc 58; Set W, as logged)

| System | Val | Test | Jharkhand | Test − NONE [95% CI] |
|---|---|---|---|---|
| NONE | 0.533 | 0.588 | 0.426 | — |
| **L1, 1 s grid (picked on val)** | 0.577 | 0.606 | 0.455 | **+0.018 [+0.003, +0.035] → KEEP** |
| L1, 2 s grid | 0.570 | 0.605 | 0.460 | +0.017 [+0.000, +0.036] |
| L1, UNION-F1 crops | 0.559 | 0.593 | 0.434 | +0.005 [−0.010, +0.021] |
| L1, 1 s grid + UNION-F1 | 0.567 | 0.604 | 0.443 | +0.017 [+0.000, +0.035] |
| L3, UNION-F1 | 0.584 | 0.609 | 0.481 | +0.021 [−0.005, +0.037] |
| L3, 1 s grid | 0.597 | 0.621 | 0.472 | +0.034 [+0.011, +0.043] |
| L3, 1 s grid + UNION-F1 | 0.592 | 0.627 | 0.496 | +0.039 [+0.014, +0.057] |

---

## 7. Amendment 6: grid vs the final model (doc 58; **Set I**)

The V5-view pipeline matches Amendment 4 to 3 decimals. On Set I, L3 UNION-F1 reproduces doc 56 exactly.

| System | Val | Test | Jharkhand | Test − NONE [95% CI] | Test − UNION-F1 [95% CI] | Calibrated F1 |
|---|---|---|---|---|---|---|
| NONE | 0.569 | 0.602 | 0.426 | — | — | |
| L1, UNION-F1 | 0.597 | 0.607 | 0.434 | +0.005 [−0.013, +0.023] | — | |
| **L1, 1 s grid** | 0.616 | 0.621 | 0.454 | **+0.019 [+0.003, +0.036] → KEEP** | +0.014 [−0.001, +0.030] | |
| L3, UNION-F1 (old final model) | 0.623 | 0.624 | 0.481 | +0.022 [−0.007, +0.036] | — | **0.619** |
| **L3, 1 s grid → new final model** | **0.637** | 0.637 | 0.472 | +0.034 [+0.011, +0.045] | +0.012 [−0.005, +0.028] | 0.596 |
| L3, 1 s grid + UNION-F1 | 0.632 | 0.642 | 0.496 | +0.040 [+0.010, +0.055] | +0.018 [+0.006, +0.032] | 0.612 |

Final-model rule (highest val among the L3 rows): **L3, 1 s grid**.

---

## 8. Amendment 5: Bird MixIT separation (doc 58; Set I)

| System | Val | Test | Jharkhand | Test − NONE [95% CI] | Calibrated F1 |
|---|---|---|---|---|---|
| NONE | 0.569 | 0.602 | 0.426 | — | |
| L1, MixIT 4 sources | 0.573 | 0.603 | 0.425 | +0.001 [−0.002, +0.006] | |
| **L1, MixIT 8 sources (picked on val)** | 0.576 | 0.594 | 0.422 | **−0.008 [−0.019, +0.003] → NOT KEPT** | |
| L1, MixIT + UNION-F1 | 0.600 | 0.608 | 0.427 | +0.006 | |
| L1, MixIT + grid | 0.621 | 0.623 | 0.453 | +0.021 [+0.005, +0.040] | |
| L3, MixIT | 0.597 | 0.623 | 0.479 | +0.021 [+0.001, +0.030] | 0.603 |
| L3, MixIT + UNION-F1 | 0.615 | 0.626 | 0.477 | +0.023 | 0.620 |
| L3, 1 s grid (final model) | **0.637** | 0.637 | 0.472 | +0.034 [+0.007, +0.046] | 0.596 |
| L3, MixIT + grid | 0.637 (−0.0007) | **0.646** | 0.484 | +0.044 [+0.020, +0.055] | 0.605 |

- MixIT vs UNION-F1 crops (L1): test −0.013, val −0.021.
- L3 MixIT + grid vs the old final model: test +0.022 [+0.005, +0.037].
- Not picked, because its val is below the grid alone.

---

## 9. Amendment 7: improving the grid model (doc 58; Set I)

Training for 7b: 34,970 human crops + 169,812 grid crops (29% of the grid crops cover a call). 250 species have a positive.

| System | Val | Test | Jharkhand | Test − final model [95% CI] | Calibrated F1 |
|---|---|---|---|---|---|
| **L3, 1 s grid (final model)** | **0.637** | 0.637 | 0.472 | — | 0.596 |
| 7a: L3, 1 s + 2 s grids | 0.633 | 0.641 | **0.489** | +0.004 [−0.010, +0.021] → **NOT KEPT** | **0.616** |
| 7b: L3, 1 s grid + trained head | 0.635 | **0.645** | 0.483 | +0.008 [−0.002, +0.017] → **NOT KEPT** | 0.604 |
| L3, both (descriptive) | 0.635 | 0.632 | 0.481 | −0.005 [−0.016, +0.013] | 0.603 |
| L1, 1 s grid | 0.616 | 0.621 | 0.455 | — | |
| L1, 1 s + 2 s | 0.616 | 0.625 | 0.459 | +0.004 [−0.010, +0.017] | |
| L1, grid + trained head | 0.616 | 0.621 | 0.455 | +0.000 [−0.000, +0.002] | |

Jharkhand vs the final model: 7a **+0.017 [+0.004, +0.039]**; 7b +0.011 [−0.001, +0.026].

---

## 10. Final model summary (Set I)

| | **Final: L3, 1 s grid** | Previous: L3, UNION-F1 | LF-1 + BirdNET | LF-1 | Perch alone |
|---|---|---|---|---|---|
| Val cmAP | **0.637** | 0.623 | 0.597 | 0.560 | — |
| Test cmAP | **0.637** | 0.624 | 0.609 | 0.597 | 0.581 (341) |
| Jharkhand | 0.472 | **0.481** | 0.467 | 0.422 | 0.418 |
| Calibrated F1 | 0.596 | **0.619** | 0.63 | 0.61 | 0.44 |
| vs same system without call branch | **+0.034 [+0.011, +0.045]** | +0.022 [−0.007, +0.036] | — | — | — |
| vs previous final model | +0.012 [−0.005, +0.028] | — | — | — | — |

### Benchmark re-score on matched species (post hoc, 1 Dec, b89; saved scores, no refitting)

Calibration: Platt on val + one global threshold on val, applied to test / Jharkhand. CIs: 500 bootstrap resamples over recordings, seed 1404.

**341 Perch species (fair head-to-head with Perch):**

| System | Val | Test | Jharkhand | Test − Perch [CI] | Jharkhand − Perch [CI] | Test P / R / F1 | Jharkhand P / R / F1 |
|---|---|---|---|---|---|---|---|
| Perch alone | 0.515 | 0.581 | 0.418 | — | — | 0.782 / 0.309 / 0.443 | 0.497 / 0.340 / 0.403 |
| Baseline A | 0.460 | 0.398 | 0.289 | −0.183 [−0.230, −0.117] | −0.129 [−0.173, −0.069] | 0.590 / 0.409 / 0.483 | 0.467 / 0.321 / 0.380 |
| LF-1 | 0.543 | 0.609 | 0.422 | +0.028 [−0.001, +0.046] | +0.004 [−0.013, +0.027] | 0.877 / 0.486 / 0.626 | 0.602 / 0.329 / 0.426 |
| **Final (L3, 1 s grid)** | **0.631** | **0.650** | **0.472** | **+0.069 [+0.027, +0.082]** | **+0.054 [+0.015, +0.086]** | 0.855 / **0.568 / 0.682** | 0.599 / **0.381 / 0.465** |

**Set I** (Perch undefined for some species, so no Perch row):

| System | Val | Test | Jharkhand | Test P / R / F1 | Jharkhand P / R / F1 |
|---|---|---|---|---|---|
| Baseline A | 0.486 | 0.397 | 0.289 | 0.553 / 0.420 / 0.477 | 0.466 / 0.321 / 0.380 |
| LF-1 | 0.560 | 0.597 | 0.422 | 0.790 / 0.493 / 0.607 | 0.602 / 0.329 / 0.426 |
| Final (L3, 1 s grid) | 0.637 | 0.637 | 0.472 | 0.778 / 0.483 / 0.596 | 0.611 / 0.352 / 0.446 |

## 11. Decision ledger (everything since meeting 2)

| Test | Doc | Decision |
|---|---|---|
| WP2 learned vs simple (human timing) | 49 | LEARNABLE NEEDED |
| WP2 slots | 49 | ADD NOTHING |
| WP3 detector × BirdNET | 49 | NOT ESTABLISHED |
| WP5 PANNs detector | 49 | STOP |
| WP6 mammal expert | 49 / 55 | KEEP (narrow) / NOT KEPT on L3 |
| Union (RECALL / F1) | 53 | STOP / NOT KEPT |
| Robust CRNN | 53 | NOT KEPT |
| RT-DETR A / B | 53 | WEAK / STOP |
| BirdNET detector | 55 | STOP (gate), NOT KEPT |
| Learned combiner | 55 | NOT KEPT |
| CRNN + Peru | 55 | NOT KEPT |
| Found / missed calls | 58 | Missed calls carry the gain (CRNN) |
| Boundaries, false alarms | 58 | NOT SHOWN |
| Coverage checks | 58 | CRNN windows matter; others NOT SHOWN |
| A2 novelty re-selection | 58 | NOT KEPT |
| A3 novelty ceiling | 58 | NOT SHOWN |
| **A4/A6 1 s grid** | 58 | **KEEP → new final model** |
| A5 Bird MixIT | 58 | NOT KEPT |
| A7a multi-scale grid | 58 | NOT KEPT |
| A7b trained head on grid | 58 | NOT KEPT |
