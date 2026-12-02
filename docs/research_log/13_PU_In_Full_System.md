# Does the PU loss still help inside the full system?

*Decision rule written 16 November 2026, **before** the run. Results are added below it and the rule is not edited.*

**Question.** Pilot 1 (doc 12) showed the PU loss beats the naive loss for the linear head *on its own*. The best system (doc 11) fuses that head with Perch, giving the head only 0.1–0.7 of the weight. Does the PU gain survive this step?

**Setup.** This is the doc 11 pipeline with one change: the PU head (c = 0.3, as picked on val in pilot 1) replaces head A.
- The head is refit by `src/b23_pu_refit.py` and checked against the pilot's stored scores.
- `src/b16_fusion.py` and `src/b18_calibration.py` then run **unchanged**. This re-picks the fusion weights, Platt parameters and global threshold on val.
- Comparison script: `src/b24_pu_system_compare.py`.
- Paired bootstrap over recordings (500).

**Decision rule.**
- **KEEP PU** if the PU system beats the doc 11 system on test by **≥ +0.01** on either cmAP or target-species cmAP, with a 95% CI above 0, **and** test micro-F1 is not lower by more than 0.01.
- **STOP** otherwise. The project's system stays Fusion(A) + calibration, and PU is reported as a head-level result that fusion absorbs.

test_region is reported but does not decide.

## Results

*(added after the run)*

*Run 16 November 2026, code unchanged.*
- **Refit check:** the refit PU head matches the pilot's stored scores (max |diff| 0.004; test cmAP 0.408).
- **Fusion weights picked on val for the PU head:** birds 0.5, frogs 0.2, mammals 0.6.
- **Calibration:** λ = 1.0, global threshold p ≥ 0.35.

| test | doc 11 system (naive loss) | Same system, PU loss | PU − doc 11 [95% CI] |
|---|---|---|---|
| cmAP | **0.582** | 0.581 | −0.001 [−0.016, +0.013] |
| target-species cmAP | 0.797 | **0.808** | +0.010 [−0.001, +0.020], P(>0) = 0.96 |
| micro-F1 (global threshold)* | **0.605** | 0.488 | about −0.12 [−0.21, −0.06] |
| precision / recall | 0.755 / **0.505** | 0.748 / 0.362 | |
| top-1, single-species windows | **0.762** | 0.640 | [−0.17, −0.07] |
| empty-window false alarms | 19% | **14%** | |

| test_region | doc 11 | PU | PU − doc 11 |
|---|---|---|---|
| cmAP | 0.417 | **0.423** | +0.007 [−0.003, +0.026] |
| target-species cmAP | 0.721 | **0.733** | +0.012 [−0.001, +0.027] |
| micro-F1* | **0.456** | 0.399 | [−0.10, −0.02] |
| top-1 | **0.577** | 0.517 | [−0.10, −0.01] |

\*F1 point values are from b18's evaluation (as in doc 11). The F1 CI comes from `b24` (computed over all informative species; there test F1 is 0.611 vs 0.492).

**Against the rule:**
- **cmAP:** −0.001, so no gain ✘.
- **Target-species cmAP:** +0.010, just reaching the size threshold, but the CI includes 0 ✘.
- **micro-F1:** down about 0.12, with the CI entirely below 0 ✘.

**→ STOP.** The project's system stays Fusion(A) + calibration.

**What happened:**
1. **Fusion absorbs the ranking gain.** The head alone was +0.021 cmAP; fused, Perch carries most species and the gain is gone (uncalibrated fusion: 0.000 [−0.015, +0.014]).
2. **PU hurts detection and within-window ranking on test, but not on val.** On val, PU's F1 is 0.754 vs 0.749 and top-1 0.855 vs 0.862, so the threshold looked fine. On test, recall collapses (0.36 vs 0.51) and top-1 falls 0.12.
   - PU stops penalising non-target species, so it scores them higher. Their calibrated scores shift between val and test more than the naive head's do.
   - In single-species windows, these species then outrank the boxed one.
3. **A small, consistent but unproven upside.** Target-species cmAP is up about 0.01 on both test splits, and empty-window false alarms are lower (14% vs 19%; test_region 21% vs 26%). This suggests PU helps where the labels are complete. Testing that properly needs fully labelled audio (doc 09, plan 5.3), not more tuning here.

**Files:**
- `src/b23_pu_refit.py`, `src/b24_pu_system_compare.py`, `src/b24a_rebuild_cal_scores.py` (fallback, not used).
- `results/pu_base/` (PU head in the b12 format, target sets).
- `results/fusion_pu/`, `results/calibration_pu/`, `results/pu_system_compare/`.
