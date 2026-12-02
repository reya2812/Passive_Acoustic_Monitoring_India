# Quick win 2: per-species calibration of the fused scores

*Run 15 November 2026. Second step of plan 5.1 (doc 09), applied to the fusion from doc 10. It targets problem 8 (poor calibration, many false alarms) and the side effect fusion introduced: species could no longer be compared within a window. Same data, splits, features and saved classifiers. Calibration was fitted on val only, and test and test_region were evaluated after every choice was fixed.*

## 1. Why

After fusion, a species' score comes from one of three places, each on its own scale:
- the fused logit (321 species);
- Perch's logit alone (20 species);
- our classifier's logit alone (15 species).

So a high score for one species did not mean the same as a high score for another. Top-1 on single-species windows fell from 0.72 (A) to 0.46, and one threshold could not serve every species.

## 2. What we did (`src/b18_calibration.py`)

**Hierarchical Platt scaling.** Each species gets `p = sigmoid(a · score + b)`, with `a > 0`.
1. **Group prior.** One `(a, b)` per score source, fitted on all val windows × species of that group. The Perch-only group takes its prior from Perch's logits pooled over all 341 Perch species, because its own 20 species have almost no val positives.
2. **Species fit.** Each species is fitted on val with a penalty `λ` that pulls it toward its group prior. A species with few val positives therefore stays close to the prior.
   - `λ` is chosen by 2-fold cross-fitting on val, with folds grouped by recording. Chosen values: λ = 1 for fusion and for Perch, λ = 1000 for A.
   - A species' slope can drop to at most a tenth of its group's.
3. **Thresholds compared:**
   - per-species val max-F1;
   - one probability threshold for every species, tuned on val (fusion: p ≥ 0.3);
   - plain p ≥ 0.5.

**Why cmAP cannot change.** Calibration preserves each species' ranking of windows, so per-species AP and cmAP stay the same. The script asserts this. The gain shows up in comparisons *across* species and in thresholding.

**Reporting.** Val numbers use out-of-fold calibration, so they aren't fitted on themselves. Test numbers use the fit on all of val.

## 3. Results

### Ranking species within a window

| | A | Fusion (raw, doc 10) | **Fusion + calibration** | Paired change (95% CI) |
|---|---|---|---|---|
| test top-1, single-species windows | 0.718 | 0.458 | **0.762** | **+0.30 [+0.18, +0.42]** |
| test sample-mAP | 0.711 | 0.577 | **0.791** | **+0.21 [+0.14, +0.29]** |
| test_region top-1 | 0.498 | 0.492 | **0.577** | +0.09 [−0.01, +0.18], P(>0) = 0.97 |
| test_region sample-mAP | 0.565 | 0.573 | **0.634** | +0.06 [−0.01, +0.13] |

Calibration reverses the ranking loss from fusion. Fusion is now **better than A** at naming the right species in a window (0.76 vs 0.72), and it keeps fusion's +0.195 cmAP.

### One precision–recall curve across all species (micro-AP)

| | A (calibrated) | Perch (calibrated) | Fusion (raw) | **Fusion + calibration** |
|---|---|---|---|---|
| test micro-AP | 0.463 | 0.411 | 0.337 | **0.646** |
| test precision at 50% recall | 0.51 | 0.25 | – | **0.76** |
| test_region micro-AP | **0.387** | 0.300 | 0.298 | 0.377 |

Calibrated vs raw fusion: test +0.31 [+0.19, +0.40]; test_region +0.08 [+0.01, +0.16].

### Detection (val-tuned thresholds)

| test | A (doc 08) | Perch (doc 08) | Fusion (raw) | **Fusion + cal, p ≥ 0.3** | Fusion + cal, p ≥ 0.5 |
|---|---|---|---|---|---|
| precision | 0.245 | 0.505 | 0.458 | **0.755** | 0.794 |
| recall | 0.514 | **0.606** | **0.629** | 0.505 | 0.405 |
| micro-F1 | 0.332 | 0.551 | 0.530 | **0.605** | 0.537 |
| empty windows with any detection | 65% | 31% | 40% | **19%** | 13% |

| test_region | A | Perch | Fusion (raw) | **Fusion + cal, p ≥ 0.3** |
|---|---|---|---|---|
| precision | 0.112 | 0.240 | 0.294 | **0.590** |
| recall | 0.387 | **0.521** | 0.500 | 0.372 |
| micro-F1 | 0.174 | 0.328 | 0.370 | **0.456** |
| empty windows with any detection | 98% | 70% | 59% | **26%** |

Out-of-fold val shows the same picture: precision 0.42 → 0.66, F1 0.54 → 0.62, empty-window detections 46% → 21%.

## 4. What this means

1. **Calibration fixes what fusion broke.** Species are comparable again, and within-window ranking now beats every earlier model on test.
2. **It also gives us one simple, usable detection rule: p ≥ 0.3 for every species.**
   - Test precision: 0.46 → 0.76.
   - False alarms on empty windows: 40% → 19%.
   - On the held-out region, empty-window false alarms fell from 98% (A) to 26%, the largest improvement on problem 8 so far.
3. **The cost is recall.** It falls 0.63 → 0.51 on test and 0.50 → 0.37 on the held-out region. The threshold can be moved for a recall-first use; p ≥ 0.3 is the val-F1 optimum.
4. **Per-species thresholds are now worse than one global threshold** (test F1 0.51 vs 0.61). Tuning 336 thresholds on val with few positives each overfits. A shared threshold on calibrated probabilities avoids that.
5. **The probabilities are only roughly right on test.** On test, pairs given 0.1–0.6 are true more often than predicted: for example, p ≈ 0.3 is right 54% of the time. Val and test differ in how often each species appears, and incomplete labels push the val fit down. Our labels can't tell those two apart (problem 1).
6. **Overlap recall dropped with the stricter threshold.** 2-species windows fell from 0.52 to 0.44, and the hardest slices held (3+ species 0.56, cross-taxon 0.64). Overlap remains a job for the core methods (5.2), not for calibration.

## 5. Caveats

- **A bug was caught and fixed during this run.** In the first fit, the 20 Perch-only species got a slope of about 0, because their own pooled prior had almost no positives. That tied all their scores and dropped cmAP from 0.582 to 0.516, which should be impossible for a monotone calibration. Two changes fixed it: the Perch-pooled prior and the slope floor. A check now stops the run if cmAP moves. The failed run is kept in `results/calibration_v1_collapsed/`.
- **The global threshold (0.3) was chosen on val after calibration was fitted on all of val**, so it is slightly favourable to val. Test is unaffected.
- **Precision is still a lower bound.** Problem 1 (incomplete labels) applies to all of these numbers.

## 6. Where we are, and next

The best system so far is **Fusion(A) + hierarchical calibration + p ≥ 0.3**:

| | test cmAP | top-1 | micro-F1 | precision | empty-window false alarms |
|---|---|---|---|---|---|
| Baseline A | 0.387 | 0.718 | 0.332 | 0.245 | 65% |
| **Now** | **0.582** | **0.762** | **0.605** | **0.755** | **19%** |

On the held-out region: cmAP 0.289 → 0.417, F1 0.174 → 0.456, empty-window false alarms 98% → 26%.

**Next quick wins (plan 5.1):**
- Mixing seeds 1405 and 1406, plus the mixing-label variants ("drop-if-quiet", p_mix 0.25). Re-check B under the full Fusion + calibration pipeline.
- Listen to a sample of the remaining false alarms to see how many are real unlabelled calls.

## 7. Files

- **Code:** `src/b18_calibration.py` (hierarchical Platt, λ by grouped cross-fitting, three threshold rules, paired bootstrap).
- **Results:** `results/calibration/`:
  - metrics.json, with every row for val (out-of-fold), test and test_region, the reliability tables and λ curves;
  - platt_*.npz, the parameters;
  - scores.npz, the calibrated fusion logits in float32;
  - run.log.
