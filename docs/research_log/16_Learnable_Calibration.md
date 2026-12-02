# Learnable and context-aware calibration (meeting point 1)

*Plan and decision rule written 17 November 2026, **before** any run. Results are added below and the rule is not edited.*

## Why

- **The doc 11 system** uses hierarchical Platt with one global threshold, p ≥ 0.3.
- **Doc 15 found** that 68% of test misses are in species the system ranks well (AP ≥ 0.7). That is a decision-rule problem.
- **Honest note:** that motivation came from looking at test. To keep the test fair, everything below is chosen on val only, and the pass mark is fixed here.

**What val can support (checked before writing this):**
- 48 of the 81 test species, and 28 of the 47 test_region species, have **no val positives**.
- Species with ≥ 5 val positives hold only about half of the test positives.

So per-species parameters can reach at most half the problem. That is why we also test parameters shared across species.

**Already ruled out (doc 11):** raw per-species max-F1 thresholds. They gave test F1 0.51 vs 0.61 because they overfit val.

## Variants (fixed list)

All are fitted on val only, on top of the doc 11 calibrated logit `z`. Only "informative" species take part: seen in train, or with a Perch class.

| | Name | What is learned on val |
|---|---|---|
| V0 | doc 11 (baseline) | One global p, as is |
| V1 | Shrunk per-species threshold | `t_j = t_global + n_j/(n_j + k) · (t_j^maxF1 − t_global)`. Here n_j is the number of val positives; k is picked from {1, 3, 10, 30, 100} by cross-fitting. Species with no val positives keep t_global. |
| V2 | Group thresholds | One p per (taxon × score source) group, falling back to global for groups with < 20 val positives |
| V3 | Learned recalibration with species traits + window context | Pooled logistic model on val (window, species) pairs: `σ(β0·z + β·species traits + γ·window context)`, then a global p re-tuned on val (details below) |
| V4 | Window context only | V3 without the species traits, to separate the two effects |

**Inputs to V3/V4.** Every input is known **without labels**.
- **Species traits:** log(1 + train positive windows), has a Perch class, seen in train, score source (fused / Perch-only / head-only), taxon (birds / frogs / mammals / other).
- **Window context:**
  - window loudness (rms_dbfs, computed from the audio);
  - number of *other* species above p = 0.3 in the window (chorus size);
  - the highest other-species logit in the window;
  - `z_j − max z in the window` (how the species ranks within the window).
- **Not used:** the label-derived columns (snr_bin, min_snr_db, polyphony, overlap_type).

V3/V4 can change rankings, so cmAP is reported for them too.

**Selection.**
- All tuning (k, thresholds, model) uses 2-fold cross-fitting on val, with folds grouped by recording.
- The variant with the best **out-of-fold val micro-F1** is "the pick".
- All variants are reported on test, but only the pick decides.
- Val `z` itself is in-sample from b18's fit on all of val. This affects every variant the same way.

## Decision rule

**KEEP** the pick if it beats V0 on test on all three of:
1. micro-F1 up by **≥ +0.02**, with the 95% paired bootstrap CI (500 resamples over recordings) above 0;
2. empty-window false alarms up by **no more than 3 points**;
3. test_region micro-F1 down by **no more than 0.01**.

**STOP** otherwise. The system stays as doc 11, and the variant is reported as a negative result.

Precision, recall, top-1 and micro-AP are reported but do not decide.

## Results

*(added after the run)*

*Run 17 November 2026 with `src/b29_learnable_calibration.py`. Code unchanged after the rule above was written.*

### Selection on val (out-of-fold, 2 folds grouped by recording)

| | micro-F1 | precision | recall | empty-window FP |
|---|---|---|---|---|
| V0 global p (doc 11) | 0.747 | 0.760 | 0.733 | 16.1% |
| V1 shrunk per-species | 0.730 | 0.737 | 0.723 | 17.6% |
| V2 group thresholds | 0.720 | 0.721 | 0.718 | 19.0% |
| V3 species traits + context | 0.727 | 0.728 | 0.727 | 20.1% |
| **V4 context only (the pick)** | **0.748** | 0.771 | 0.726 | 15.8% |

**V1 got better the more it was shrunk** toward the global threshold. Its out-of-fold F1 by k:

| k | 1 | 3 | 10 | 30 | 100 |
|---|---|---|---|---|---|
| out-of-fold F1 | 0.673 | 0.681 | 0.700 | 0.718 | 0.730 |

The best k was the largest on the grid, and even k = 100 stays below V0. The per-species information on val is mostly noise.

### Test

| test | precision | recall | micro-F1 | empty-window FP | cmAP | Δ F1 vs V0 [95% CI] |
|---|---|---|---|---|---|---|
| V0 doc 11 | 0.755 | 0.512 | **0.611** | 19.0% | 0.582 | |
| V1 | 0.761 | 0.518 | 0.616 | 18.7% | 0.582 | +0.006 [−0.003, +0.017] |
| V2 | 0.762 | 0.510 | 0.611 | 18.0% | 0.582 | +0.001 [−0.002, +0.003] |
| V3 | 0.777 | 0.496 | 0.606 | 18.1% | 0.585 | −0.005 [−0.033, +0.029] |
| **V4 (pick)** | 0.773 | 0.484 | 0.595 | 18.1% | 0.586 | **−0.015 [−0.033, +0.006]** |

| test_region | precision | recall | micro-F1 | empty-window FP | Δ F1 vs V0 [95% CI] |
|---|---|---|---|---|---|
| V0 | 0.590 | 0.372 | **0.456** | 26.1% | |
| V1 | 0.595 | 0.374 | 0.460 | 24.8% | +0.003 [−0.004, +0.011] |
| V2 | 0.590 | 0.372 | 0.456 | 26.1% | 0.000 |
| V3 | 0.605 | 0.356 | 0.448 | 24.8% | −0.008 [−0.026, +0.007] |
| V4 (pick) | 0.595 | 0.362 | 0.450 | 25.9% | −0.006 [−0.024, +0.009] |

### Against the rule (pick = V4)
1. **Test micro-F1:** −0.015, so no gain ✘.
2. **Empty-window false alarms:** 18.1% vs 19.0%, within the limit ✓.
3. **test_region F1:** −0.006, within the limit ✓.

**→ STOP.** The system stays as doc 11 (global p ≥ 0.3). Even the best variant on test, V1 at +0.006, is far from the +0.02 pass mark, and its CI includes 0.

### Why it didn't work
1. **The species it was meant to fix are missing from val.** Of the 18 test species that rank well but are rarely detected (doc 15), **16 have zero val positives**. They hold 293 positive test windows. Any rule tuned on val leaves them at the global threshold, so no calibration method fitted on this val split can reach them.
2. **Per-species information on val is mostly noise.** V1 improves monotonically as it is shrunk back to the global threshold, which confirms doc 11's finding.
3. **Context has a real but small effect.** V4's learned weights:
   - each doubling of the number of other species above p = 0.3 lowers a species' log-odds by about 0.54 × ln 2;
   - louder windows raise it (+0.32 per SD of rms);
   - z keeps a weight of about 1.08.

   The result raises precision and cmAP a little (+0.004 on test), but costs recall. On val it ties V0, and on test it is slightly worse. This is the same "val doesn't predict test" pattern seen in doc 13.

### What this means
- **The recall gap is a data problem, not a calibration-method problem.** Fixing it needs labelled val examples of those species. Options:
  - add their recordings to a recalibration set;
  - re-split so that val covers more species (a team decision, because the splits are frozen);
  - a fully labelled audio set (plan 5.3).
- **The doc 11 system stays.** The next steps on the meeting list are context-aware modelling (point 5) and a clean call-level evaluation set (point 3).

**Files:** `src/b29_learnable_calibration.py`, `results/calibration_v2/metrics.json`, `results/calibration_v2/run.log`.
