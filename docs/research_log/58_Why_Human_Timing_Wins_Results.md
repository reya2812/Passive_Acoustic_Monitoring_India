# 58. Results: why human call timing beats detector timing (doc 57)

Raw outputs: `results/plan57/` (HPC job 18234).

## Tests 1–2 on the original CRNN detector (done 29 Nov, 05:25)

**Matching:**
- The CRNN finds **34%** of human calls on test (Jharkhand 38%, val 52%).
- **52%** of its test intervals hit a call.

**Every call set through the same L1 fit:**

| Call set | Val | Test | Jharkhand | Test − NONE [95% CI] |
|---|---|---|---|---|
| NONE (no call branch) | 0.533 | 0.588 | 0.426 | — |
| **All human calls** | 0.595 | 0.651 | 0.469 | **+0.063 [+0.038, +0.082]** |
| **Human calls the CRNN found** | 0.555 | 0.580 | 0.430 | **−0.008 [−0.029, +0.022]** |
| **Human calls the CRNN missed** | 0.556 | 0.633 | 0.432 | **+0.046 [+0.018, +0.058]** |
| Random human calls, same count as found (mean of 5) | 0.556 | 0.601 | 0.423 | +0.013 (range −0.006 to +0.022) |
| Random human calls, same count as missed (mean of 5) | 0.560 | 0.602 | 0.436 | +0.014 (range +0.008 to +0.023) |
| CRNN intervals that hit a call (TP) | 0.539 | 0.582 | 0.422 | −0.006 [−0.027, +0.013] |
| All CRNN intervals (the real system) | 0.550 | 0.591 | 0.423 | +0.003 [−0.019, +0.021] |

**Pre-registered decisions:**

| Test | Result | Decision |
|---|---|---|
| 1, found vs random | mean −0.021; 2 of 5 CIs below 0 (the rule needs 3) | NO DIFFERENCE (narrowly) |
| 1, missed vs random | mean **+0.032**; 4 of 5 CIs above 0 | **RIGHT CALLS**: the missed calls are the valuable ones |
| 2, boundaries (human found − detector TP) | −0.002 [−0.018, +0.017] | NOT SHOWN |
| False alarms (TP − all intervals) | −0.008 [−0.023, +0.008] | NOT SHOWN |

**Boundary errors on matched pairs (test).** The median start error is 10 ms and the end error 13 ms, and the length ratio is 0.97. CRNN boundaries are as tight as human ones.

### What it shows

1. **Suspect (a) is right.** The calls the CRNN finds give **no gain at all, even with human boundaries** (−0.008). The calls it misses carry almost all of the human-timing gain (+0.046 of +0.063). A random set of human calls of the same size does better than the found set (+0.013).
2. **Suspects (b) and (c) are not the problem.** Boundaries are tight, and dropping the false alarms doesn't help.
3. **Why are the found calls useless? (post hoc, labelled).** They cluster in fewer places:

   | Test calls | Windows with ≥ 1 call | (window, species) pairs | Recordings |
   |---|---|---|---|
   | All human | 1,695 | 2,451 | 133 |
   | Found by CRNN | **821** | **1,053** | **77** |
   | Random, same count | 1,126 | 1,339 | 124 |
   | Missed | 1,381 | 1,774 | 127 |

   - The CRNN finds many calls in the same busy windows and recordings (choruses), which repeat what whole-clip Perch already hears.
   - It misses calls spread across many windows and species, which is where the crop adds new evidence.
   - Per-call "added evidence" is small on average for both groups, so the value comes from **coverage of windows and species**, not from individual calls being special.
4. **What this means for the detector.** More recall is the wrong target. The right target is **coverage: at least one good call per (window, species)**, especially in windows where whole-clip Perch is unsure. This is a concrete, new training and selection objective (see the next steps below).

## Tests 1–2 on UNION-F1, the final model's detector (done 06:16)

UNION-F1 finds **42%** of human calls on test. Crop scores were recomputed (job 18234, step 2), and they reproduce the stored scores exactly.

| Call set | Val | Test | Jharkhand | Test − NONE [95% CI] |
|---|---|---|---|---|
| All human calls | 0.595 | 0.651 | 0.469 | +0.063 [+0.038, +0.082] |
| **Found by UNION-F1** | 0.556 | 0.589 | 0.436 | **+0.002 [−0.022, +0.033]** |
| **Missed by UNION-F1** | 0.548 | 0.621 | 0.415 | **+0.033 [+0.011, +0.048]** |
| Random, same count as found (mean of 5) | 0.564 | 0.611 | 0.430 | +0.023 (range +0.014 to +0.034) |
| Random, same count as missed (mean of 5) | 0.554 | 0.600 | 0.432 | +0.012 (range +0.003 to +0.025) |
| UNION-F1 TP intervals | 0.541 | 0.585 | 0.429 | −0.003 |
| All UNION-F1 intervals | 0.559 | 0.593 | 0.434 | +0.005 |

**Pre-registered decisions:**

| Test | Result | Decision |
|---|---|---|
| 1, found vs random | mean −0.022, 1 of 5 CIs below 0 | NO DIFFERENCE |
| 1, missed vs random | mean +0.022, 1 of 5 CIs above 0 | NO DIFFERENCE |
| 2, boundaries | +0.005 [−0.017, +0.035] | NOT SHOWN |
| False alarms | −0.008 | NOT SHOWN |

Boundary errors: median 14 ms (start) and 22 ms (end).

**Descriptive, found vs missed (test):**

| | Found | Missed |
|---|---|---|
| Whole-clip Perch logit for the call's own species (median) | **5.23** | **1.01** |
| Share overlapping another call | 32% | 10% |

**Reading:**
- The direction is the same as for the CRNN: **found calls give about 0**, while missed calls and random calls give +0.02 to +0.03.
- The pre-registered contrasts are not significant for UNION-F1.
- A new difference from the CRNN: UNION-F1's found calls are ones whole-clip Perch is **already confident about** (median logit 5.2 vs 1.0). YOLO, which is in the union, picks out loud, clear calls.
- So, for UNION-F1, the "already-known calls" explanation *is* supported. For the CRNN it was not: there, found and missed calls had similar clip logits (1.30 vs 1.21) and the difference was coverage.

## Test 3: trained call head on Perch embeddings (done 06:38)

- Training: train_fit crops, 34,970 human + 46,424 UNION-F1 crops (48% of the detector crops match a call); 250 species have a positive.
- **Picked on val: linear** (val of F_D + T_D: linear 0.561, MLP 0.556).

| System (L1 fit) | Val | Test | Jharkhand | Test − NONE [95% CI] |
|---|---|---|---|---|
| F_D: frozen Perch on UNION-F1 crops | 0.559 | 0.593 | 0.434 | +0.005 [−0.013, +0.022] |
| T_D: trained head only | 0.541 | 0.579 | 0.423 | −0.008 |
| **F_D + T_D** | 0.561 | 0.594 | 0.434 | +0.006 [−0.009, +0.023] |
| F_D + BN | 0.584 | 0.609 | 0.481 | +0.021 [−0.004, +0.036] |
| F_D + T_D + BN | 0.585 | 0.612 | 0.478 | +0.024 [−0.004, +0.040] |
| F_H: frozen Perch on human crops | 0.595 | 0.651 | 0.469 | +0.063 [+0.035, +0.085] |
| **F_H + T_H: + trained head on human crops** | **0.658** | **0.661** | **0.526** | **+0.073 [+0.044, +0.097]** |

**Rule:** F_D + T_D − F_D = **+0.002 [−0.001, +0.004] → NOT SHOWN.** For the L3 versions: +0.002 [−0.001, +0.011]. Calibrated F1 is 0.619 → 0.622.

**Reading:**
1. **On detector crops the trained head adds nothing.** This fits tests 1–2: the detector's crops are in windows where little is left to gain, so a better classifier on them can't help.
2. **On human crops the trained head adds a lot** (descriptive, no rule):
   - val +0.062, Jharkhand **+0.057**;
   - test +0.010 [−0.007, +0.028];
   - human-timing system with the head: Jharkhand 0.526, the highest of any system in the project.

   So the classifier side *can* extract more from the right calls. Once a detector reaches the right calls, the trained head should be added.
3. **So the bottleneck is which calls are cropped, not how they are classified.**

## Next steps implied (to be pre-registered as a doc 57 amendment before any run)

- Judge detectors by **(window, species) coverage**, not call recall.
- Pick intervals per window to cover distinct calls, e.g. at most one or two per species-like cluster, instead of the top 10 by score.
- Train the detector with weights that favour windows with few calls (isolated calls) over chorus windows.

## Amendment 1: coverage checks A and B (job 18237, done 07:20)

Human calls only, same L1 fit. Test coverage counts are per set.

### CRNN

| Set | Calls | Windows | (window, species) | Recordings | Test | Test − NONE |
|---|---|---|---|---|---|---|
| H_detwin (all calls in detector windows) | 4,517 | 821 | 1,302 | 77 | — | — |
| H_otherwin (all calls elsewhere) | 1,709 | 874 | 1,149 | 109 | — | — |
| R_spread (mean of 5) | ~1,656 | ~1,656 | ~1,656 | 133 | — | — |
| R_found (mean of 5) | ~2,706 | ~1,126 | ~1,339 | 124 | 0.601 | +0.013 |

- **Check A: H_otherwin − H_detwin = +0.039 [+0.009, +0.052] → WINDOWS MATTER.** Jharkhand +0.019 [−0.004, +0.038]; val −0.009.
  1,709 calls outside the CRNN's windows are worth more than 4,517 calls inside them.
- **Check B: R_spread − R_found = mean −0.011, 0 of 5 CIs above 0 → NOT SHOWN.** Jharkhand +0.017, val +0.003.
  R_spread uses one call per window (count matched to H_found, so ~40% fewer calls than R_found), and spreading alone did not help on test.

### UNION-F1

| Set | Calls | Windows | (window, species) | Recordings |
|---|---|---|---|---|
| H_detwin | 5,113 | 1,145 | 1,808 | 105 |
| H_otherwin | 1,113 | 550 | 643 | 92 |
| R_spread (mean of 5) | ~2,159 | 1,695 | ~1,901 | 133 |

- **Check A: −0.002 [−0.026, +0.020] → NOT SHOWN.** Jharkhand +0.003, val −0.014.
- **Check B: mean +0.001, 0 of 5 CIs above 0 → NOT SHOWN.** Jharkhand +0.014, val +0.008.

### Reading

- **For the CRNN, which windows it covers is what matters:** the windows it never touches hold more of the human-timing gain than all the calls in its windows. This matches its narrow coverage (821 of 1,695 windows, 77 of 133 recordings).
- **For UNION-F1, coverage is not the explanation.** It already reaches 1,145 windows and 105 recordings, and its windows vs the rest are equal. Its problem is the one shown above: the calls it picks inside each window are ones whole-clip Perch already knows (logit 5.2 vs 1.0).
- **Spreading calls evenly, by itself, does not help** on either detector (check B). Window coverage is not the whole story; *which call* inside a window still matters.
- **Implication for re-selection:** a per-window cap alone is unlikely to help UNION-F1. The more promising selection signal is "prefer calls whose species whole-clip Perch is unsure about" (low clip logit). Any such run gets its own doc 57 amendment first, with the crop budget held comparable.

## Amendment 2: choose detector crops Perch is unsure about (job 18312, done 16:09)

Label-free selection among UNION-F1 intervals, L1 fit.

| Set | Val | Test | Jharkhand | Test − NONE [95% CI] | Test intervals | Windows |
|---|---|---|---|---|---|---|
| NONE | 0.533 | 0.588 | 0.426 | — | 0 | 0 |
| D_all (all intervals) | 0.559 | 0.593 | 0.434 | +0.005 [−0.013, +0.022] | 5,923 | 1,872 |
| NOVEL 25% | 0.543 | 0.584 | 0.429 | −0.004 | 1,261 | 785 |
| NOVEL 50% | 0.554 | 0.598 | 0.427 | +0.010 [−0.010, +0.023] | 2,812 | 1,335 |
| **NOVEL 75% (picked on val)** | 0.558 | 0.593 | 0.436 | +0.005 [−0.013, +0.023] | 4,477 | 1,657 |
| CONF 25% | 0.538 | 0.583 | 0.418 | −0.005 | 1,182 | 933 |
| CONF 50% (picked on val) | 0.547 | 0.572 | 0.421 | −0.016 [−0.029, −0.003] | 2,454 | 1,466 |
| CONF 75% | 0.543 | 0.582 | 0.426 | −0.006 | 4,550 | 1,696 |
| RAND 75% (5 seeds) | 0.547–0.555 | 0.584–0.597 | 0.415–0.432 | −0.004 to +0.010 | ~4,440 | ~1,700 |

**Pre-registered decisions:**
- Rule 1: NOVEL 75% − D_all = **+0.001 [−0.008, +0.006] → NOT KEPT** (val −0.001).
- Rule 2: NOVEL 75% − RAND 75% = mean **+0.002**, 0 of 5 CIs above 0 → **NOT SHOWN**.
- Reported, no rule: NOVEL 75% − CONF 50% = +0.021 [+0.001, +0.038]. Dropping crops by detector confidence *hurts* (CONF 50% is below NONE), while dropping by novelty does not.

**Reading:**
- Re-choosing among the detector's existing intervals does nothing: novelty-based, confidence-based and random subsets all land around the same 0.58–0.60. The final model is unchanged.
- Keeping only the detector's most confident crops is the worst choice, which fits the earlier finding that confident crops are calls Perch already knows.
- Together with tests 1–3 and checks A/B: **the missing gain is in calls the detector never proposes**, so it cannot be recovered by post-processing. The only remaining lever is the detector itself, for example training it to favour calls whose species whole-clip Perch is unsure about (needs GPU and its own amendment).

## Amendment 3: are the calls Perch is unsure about worth finding? (job 18335, done ~17:10)

Human calls only, budget f = 0.55 (UNION-F1's found fraction, all splits), L1 fit.

| Set | Val | Test | Jharkhand | Test − NONE [95% CI] | Test calls | Windows | Recordings |
|---|---|---|---|---|---|---|---|
| NONE | 0.533 | 0.588 | 0.426 | — | 0 | 0 | 0 |
| H_found (UNION-F1's calls) | 0.556 | 0.589 | 0.436 | +0.002 [−0.022, +0.031] | 2,650 | 1,145 | 105 |
| R_found (mean of 5) | 0.564 | 0.611 | 0.430 | +0.023 | ~3,390 | ~1,275 | ~128 |
| **H_NOVEL (label-free)** | **0.580** | **0.626** | 0.427 | **+0.038 [+0.011, +0.065]** | 3,404 | 1,311 | 124 |
| H_ANTI (lowest novelty) | 0.536 | 0.592 | 0.437 | +0.004 [−0.012, +0.012] | 3,514 | 1,170 | 126 |
| H_UNSURE (uses labels) | 0.583 | 0.649 | 0.440 | +0.061 [+0.033, +0.080] | 4,719 | 980 | 78 |
| H_all | 0.595 | 0.651 | 0.469 | +0.063 [+0.038, +0.082] | 6,226 | 1,695 | 133 |

**Pre-registered rule:** H_NOVEL − R_found = mean **+0.015** (val +0.016, Jharkhand −0.002), but **0 of 5** seed CIs lie above 0 → **NOT SHOWN**.

**Reported, no rule:**
- H_NOVEL − H_found = +0.036 [+0.000, +0.068] (Jharkhand −0.009).
- H_NOVEL vs H_ANTI: +0.034 test, +0.044 val.
- H_UNSURE got 4,719 test calls, more than the budget: its cut-off was set on train_fit, and test calls have lower own-species clip logits. So it is not budget-matched.

**Reading:**
- By the pre-registered rule, novelty-guided detection is **not shown to be worth a detector**, and the detector line closes here, as fixed in Amendment 3.
- The direction is consistent, though. Label-free novelty picks calls that beat random on both test and val, and that beat the least-novel calls clearly. The UNION-F1 detector's actual calls sit at the "least-novel" end (H_found ≈ H_ANTI ≈ NONE).
- The gain does **not** show on Jharkhand.
- This is the clearest description we have of what a better detector should find. It belongs in the report as the recommended direction for future work, not as a result.

## Amendment 4: fixed-grid crops instead of a detector (job 18337, done 18:55)

All 30,279 windows get crops. G1 = 1 s crops every 0.5 s (9 per window); G2 = 2 s crops every 1 s (4 per window). Crops are scored with frozen Perch (b78, the same path as F_D above), and the fits are b47 L1/L3, with λ picked on val.

| System | Val | Test | Jharkhand | Test − NONE [95% CI] |
|---|---|---|---|---|
| NONE | 0.533 | 0.588 | 0.426 | — |
| **L1_G1 (picked on val)** | **0.577** | **0.606** | 0.455 | **+0.018 [+0.003, +0.035]** |
| L1_G2 | 0.570 | 0.605 | 0.460 | +0.017 [+0.000, +0.036] |
| L1_D (UNION-F1 crops) | 0.559 | 0.593 | 0.434 | +0.005 [−0.010, +0.021] |
| L1_G1+D | 0.567 | 0.604 | 0.443 | +0.017 [+0.000, +0.035] |
| L3_D | 0.584 | 0.609 | 0.481 | +0.021 [−0.005, +0.037] |
| **L3_G1** | **0.597** | 0.621 | 0.472 | +0.034 [+0.011, +0.043] |
| L3_G1+D | 0.592 | **0.627** | **0.496** | +0.039 [+0.014, +0.057] |

**Pre-registered rule:** L1(G1) − NONE = **+0.018 [+0.003, +0.035] → KEEP.**

**Reported, no rule:**
- Grid vs the detector's crops, same pipeline:
  - L1: +0.013 [−0.001, +0.031] test, +0.018 val, +0.021 Jharkhand;
  - L3: +0.012 [−0.005, +0.027] test, +0.013 val, −0.009 Jharkhand.
- Adding the grid to UNION-F1 crops: L3 +0.018 [+0.006, +0.030] test.
- Calibrated F1 is lower for the grid: L3_D 0.619, L3_G1 0.596, L3_G1+D 0.612.

**Final model:** see Amendment 6 below.
> **Correction (19:55):** an earlier version of this paragraph said the doc 56 pipeline (V5 views) gives about +0.04 more val than this one, so the two could not be compared. **That was wrong.** The difference was the species set: these fits score cmAP over all scorable species, while doc 56 scores over the inferable species (`B.inf`). On doc 56's species set this run's L3_D reproduces doc 56 exactly (val 0.623, test 0.624, Jharkhand 0.481), so the two pipelines agree.

**Reading:**
- A dumb, label-free 1 s grid beats both NONE and the trained detector's crops in the same pipeline. Every window gets a close-up view, and that includes the faint and overlapping calls the detectors miss (tests 1–2, Amendment 3).
- **Overlap with earlier work, stated plainly:** doc 41 check B already tried a grid: 27 tiles = the same 9 time slots × 3 frequency bands, in the V5 pipeline. It gave +0.001 alone, NOT YET, CSR −0.063. Amendment 4 did not cite it.
  - The difference here is **full-band** crops and the frozen-Perch path.
  - So the frequency bands were probably what hurt: max over 27 band-limited tiles raised absent species.
  - Doc 41's grid + BirdNET (0.618 test) was flagged "super-additive, not trusted". L3_G1 here (0.621) is in the same place, so that caveat still applies until a second pipeline agrees.

## Amendment 6: the G1 grid in the final model's V5 pipeline (job 18359, done 19:51)

- V5 views were scored for all 30,279 windows (audit: 0 missing).
- The fit log scores cmAP over all scorable species, and on that metric the V5 results equal Amendment 4's to 3 decimals.
- The table below is re-scored post hoc on **doc 56's species set** (`B.inf`, `src/b87_rescore_inf.py`), the set the final-model comparison uses. The bootstrap is the same: 500, seed 1404.

| System | Val | Test | Jharkhand | Test − NONE [95% CI] | Test − UNION-F1 [95% CI] | Calibrated F1 |
|---|---|---|---|---|---|---|
| NONE | 0.569 | 0.602 | 0.426 | — | — | |
| L1_D (UNION-F1) | 0.597 | 0.607 | 0.434 | +0.005 [−0.013, +0.023] | — | |
| **L1_G1** | **0.616** | **0.621** | 0.454 | **+0.019 [+0.003, +0.036]** | +0.014 [−0.001, +0.030] | |
| L3_D = **doc 56 final model (reproduced)** | 0.623 | 0.624 | 0.481 | +0.022 [−0.007, +0.036] | — | **0.619** |
| **L3_G1** | **0.637** | 0.637 | 0.472 | +0.034 [+0.011, +0.045] | +0.012 [−0.005, +0.028] | 0.596 |
| L3_G1+D | 0.632 | **0.642** | **0.496** | +0.040 [+0.010, +0.055] | **+0.018 [+0.006, +0.032]** | 0.612 |

**Pre-registered rule:** L1_G − NONE = **+0.019 [+0.003, +0.036] → KEEP** (all-species metric, as logged: +0.018 [+0.004, +0.037]).

**Final model, by the pre-registered val rule (doc 56 §6): L3_G1 (1 s grid + whole clip + BirdNET) replaces UNION-F1 L3.** Val 0.637 vs 0.623.

**What the user should know before presenting it:**
- On test, L3_G1 is +0.012 over the old final model, but the CI includes 0, so it is not significantly better.
- It is slightly **worse on Jharkhand** (−0.009) and has **lower calibrated F1** (0.596 vs 0.619; recall 0.48 vs 0.51).
- L3_G1+D (grid + detector + BirdNET) is the only system significantly better than the old final model on test (+0.018 [+0.006, +0.032]), and it is best on Jharkhand (0.496). It was **not** picked, because its val (0.632) is below L3_G1's. Picking it would be picking by test.
- The headline does not change: **the system no longer needs a detector.** A fixed 1 s grid does at least as well as the best trained detector.
- Bird MixIT (Amendment 5) can still change the final model by val. Its fit script (b85) also scores over all species, so its result will be re-scored with b87 on `B.inf` before any comparison.

## Amendment 5: Bird MixIT separation instead of a detector (jobs 18338 + 18339, done 00:54, 30 Nov)

- All 30,279 windows were separated into 4 and into 8 sources.
- CPU time: 4 sources 3 h 05 min; 8 sources 3 h 35 min.
- cmAP is on doc 56's species set (`B.inf`, per the note added before the fit). Bootstrap: 500, seed 1404.

| System | Val | Test | Jharkhand | Test − NONE [95% CI] | Calibrated F1 |
|---|---|---|---|---|---|
| NONE | 0.569 | 0.602 | 0.426 | — | |
| L1_M4 | 0.573 | 0.603 | 0.425 | +0.001 [−0.002, +0.006] | |
| **L1_M8 (picked on val)** | **0.576** | 0.594 | 0.422 | **−0.008 [−0.019, +0.003]** | |
| L1_D (UNION-F1) | 0.597 | 0.607 | 0.434 | +0.005 | |
| L1_M8+D | 0.600 | 0.608 | 0.427 | +0.006 | |
| L3_D (old final model) | 0.623 | 0.624 | 0.481 | +0.022 | 0.619 |
| L3_M8 | 0.597 | 0.623 | 0.479 | +0.021 | 0.603 |
| L3_M8+D | 0.615 | 0.626 | 0.477 | +0.023 | **0.620** |
| **L3_G1 (current final model)** | **0.637** | 0.637 | 0.472 | +0.034 [+0.007, +0.046] | 0.596 |
| L3_M8+G1 | 0.637 (−0.0007) | **0.646** | **0.484** | **+0.044 [+0.020, +0.055]** | 0.605 |

**Pre-registered rule:** L1(M8) − NONE = **−0.008 [−0.019, +0.003] → NOT KEPT.**

**Final model by val:** **L3_G1, unchanged.** L3_M8+G1 misses it by 0.0007 on val.

**Reported, no rule:**
- MixIT vs UNION-F1 crops: L1 −0.013 test, −0.021 val. MixIT sources are worse than detector crops, and worse than nothing at L1.
- MixIT added to the grid (L3_M8+G1 vs old final model): +0.022 [+0.005, +0.037] test. It is the best test (0.646) and the best Jharkhand among grid systems (0.484). Its val ties L3_G1, so this is a test-side observation only. Choosing it would be picking by test.
- MixIT on top of detector crops changes nothing (+0.001).

**Reading:**
- Off-the-shelf bird separation does not help on its own. This repeats doc 46 (8 sources + noise filter, NOT YET); 4 sources and no filter do no better.
- Likely causes, as in doc 46:
  - the separator runs at 22.05 kHz, so it drops everything above about 11 kHz;
  - it was trained on other soundscapes;
  - separated sources carry artefacts that Perch scores as other species.
- Its small test gain on top of the grid is not supported on val, so it is not evidence for MixIT.
- **The overnight outcome stands:** a fixed 1 s grid is the only detector-free method that passed its rule. By val it is the final model.

## Amendment 7: improving the grid final model (job 18409, done 02:01, 30 Nov)

- Training for 7b: 34,970 human crops + 169,812 train_fit G1 grid crops. 29% of the grid crops cover a call. 250 species have a positive.
- cmAP is on `B.inf`. Bootstrap: 500, seed 1404.

| System | Val | Test | Jharkhand | Test − L3_G1 [95% CI] | Calibrated F1 |
|---|---|---|---|---|---|
| **L3_G1 (final model)** | **0.637** | 0.637 | 0.472 | — | 0.596 |
| L3_G12 (7a: 1 s + 2 s) | 0.633 | 0.641 | **0.489** | +0.004 [−0.010, +0.021] | **0.616** |
| L3_G1+T (7b: + trained head) | 0.635 | **0.645** | 0.483 | +0.008 [−0.002, +0.017] | 0.604 |
| L3_G12+T (descriptive) | 0.635 | 0.632 | 0.481 | −0.005 [−0.016, +0.013] | 0.603 |
| L1_G1 | 0.616 | 0.621 | 0.455 | — | |
| L1_G12 | 0.616 | 0.625 | 0.459 | +0.004 [−0.010, +0.017] | |
| L1_G1+T | 0.616 | 0.621 | 0.455 | +0.000 [−0.000, +0.002] | |

**Pre-registered rules:**
- 7a: L3_G12 − L3_G1 = +0.004 [−0.010, +0.021] → **NOT KEPT**.
- 7b: L3_G1+T − L3_G1 = +0.008 [−0.002, +0.017] → **NOT KEPT**.

**Final model: L3_G1, unchanged.** Neither test passed, and both have slightly lower val.

**Reported, no rule:**
- Both improve Jharkhand: 7a +0.017 [+0.004, +0.039], 7b +0.011 [−0.001, +0.026]. Both also improve calibrated F1, and the multi-scale grid's F1 (0.616) is back near the old final model's 0.619.
- So the grid's two weak spots against the old detector model (Jharkhand and F1) can be partly repaired. But neither repair beats the final model on val or by the pre-registered margin on test.
- The trained head adds **nothing** at L1 (+0.000). On human crops it added +0.062 val (test 3). On grid crops the learned fit gives it almost no weight.
  - Likely reason: 71% of grid crops cover no call, so the head mostly learns "no call", and the 9-crop max mostly repeats what frozen Perch already says.
  - The head needs the right *crops*, not just more crops. That matches the earlier finding that the gain lives in specific faint and overlapping calls.

**Reading:** the 1 s grid is close to what this setup can reach without better localisation. The remaining gap to human timing (val 0.650 for L3 with human crops, 0.658 with the head) needs crops placed on the right calls.
