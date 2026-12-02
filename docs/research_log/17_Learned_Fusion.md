# Learned fusion weights instead of searched ones

*Plan and decision rule written 17 November 2026, **before** any run. Results are added below and the rule is not edited.*

## Why

The doc 10 fusion is `w · Perch logit + (1 − w) · head-A logit`. It uses three numbers, one per taxon (birds 0.5, frogs 0.1, mammals 0.7), found by grid search on val. They are hyperparameters, not learned parameters. For the method to stand as a model, the weights should be **learned from training data**, with val used only to choose between models.

The earlier attempt at a learned combiner, stacking (doc 10), lost 0.10 cmAP. It refitted one classifier on all 338 Perch logits plus the embedding: far too many parameters for a few examples per species, and no explicit "how much to trust Perch" weight.

## Method (`src/b30_learned_fusion.py`)

**Step 1: honest head scores on train.** Head A is refitted 5 times on train (folds grouped by recording, seed 1404, A's own L2 = 0.1). Each train window is scored by the fold that never saw it. Without this, the head is near-perfect on its own training data and any learned weight would trust it far too much.

**Step 2: learn the fusion on train** (Perch logits P are frozen; H are the out-of-fold head logits). Two learned variants:

| | Name | Model | Parameters |
|---|---|---|---|
| LF-1 | Per-species learned weights | `s_j = a_j · P_j + c_j · H_j + b_j` | `a_j, c_j, b_j` per species, pulled toward taxon-shared values `(a_t, c_t)` by a penalty λ. Species with few positives get close to their taxon's weight. |
| LF-2 | Window-gated fusion | `s_j(x) = g(x) · a_j P_j + (1 − g(x)) · c_j H_j + b_j`, with `g(x) = σ(v · u(x) + d_taxon)` | As LF-1, plus a gate from the window's embedding (u = 32 principal components fitted on train). The gate learns *in which windows* to trust Perch more. |

- Both are fitted only on species that have a Perch class **and** train positives (the "fused" species).
- Perch-only and head-only species keep their single score, as in doc 10. Their per-species AP cannot change.
- **Val is used only to pick λ ∈ {0.01, 0.1, 1, 10}, the gate's L2 ∈ {1, 10, 100}, and between LF-1 and LF-2,** by val cmAP. No weight is fitted on val.
- At test time, H comes from head A fitted on all of train (the doc 08 head), as in doc 10.

**Primary metric: cmAP.** It needs no threshold and calibration cannot change it, so it measures the fusion itself. Detection numbers (after the unchanged b18 calibration) are run only if the learned fusion is adopted, and they do not decide.

## Decision rule

- **ADOPT** the val-picked learned fusion as the project's fusion if, against doc 10's searched fusion F0:
  - test cmAP is not worse by more than 0.01, with the 95% paired bootstrap CI (500 resamples over recordings) lower bound ≥ −0.02; **and**
  - the same holds on test_region.

  The aim is a learned method that is at least as good, not a higher score.
- **"Learned fusion is better"** may be claimed only if test cmAP is up by ≥ +0.01 with the CI above 0.
- **KEEP doc 10** otherwise, and report the learned fusion as a negative result.

Also reported (not deciding): cmAP on Perch's 341 species, by taxon, and the learned weights (share given to Perch, a/(a+c), by taxon) next to doc 10's 0.5 / 0.1 / 0.7.

## Results

*(added after the run)*

*Run 17 November 2026 with `src/b30_learned_fusion.py`. The first launch stopped at the script's own check that it rebuilds doc 10's fusion exactly. The saved scores are float16, so the tolerance was loosened to rtol 0.005 (largest error 0.2%). Nothing else changed.*

### Step 1: why the heads must be scored out-of-fold

| head A on train | cmAP |
|---|---|
| scored by the head that trained on these windows (in-sample) | **0.979** |
| scored by a head that never saw them (5-fold, out-of-fold) | **0.380** |

Any combiner trained on in-sample head scores would trust the head almost completely. That is the most likely reason the doc 10 stacking failed.

### Selection on val

| | val cmAP | Chosen setting |
|---|---|---|
| F0: doc 10 fusion (weights searched **on val**) | 0.541 | — |
| **LF-1: per-species learned weights** | **0.524** | λ = 0.1 (λ 0.01 / 0.1 / 1 / 10 → 0.519 / 0.524 / 0.519 / 0.516) |
| LF-2: window-gated | 0.514 | μ = 10 (μ 1 / 10 / 100 → 0.513 / 0.514 / 0.511) |

The pick is LF-1. F0 leads on val because its weights were tuned on val. LF-1's weights never saw val.

### Test (decides)

| cmAP | F0 (searched) | **LF-1 (learned)** | LF-2 (gated) |
|---|---|---|---|
| **test, all species** | 0.582 | **0.583** | 0.575 |
| LF-1 or LF-2 − F0 [95% CI] | | **+0.001 [−0.011, +0.014]**, P(>0) = 0.60 | −0.007 [−0.032, +0.023] |
| test, Perch's 341 species | 0.607 | **0.609** | 0.600 |
| test birds / frogs / mammals | 0.621 / 0.492 / **0.358** | **0.626 / 0.497** / 0.315 | 0.623 / 0.489 / 0.262 |
| **test_region** | 0.417 | **0.422** | 0.419 |
| LF − F0 [95% CI] | | **+0.005 [−0.007, +0.022]**, P(>0) = 0.78 | +0.002 [−0.046, +0.030] |

### Against the rule (pick = LF-1)
1. **Test:** +0.001, so not worse by more than 0.01; CI lower bound −0.011 ≥ −0.02 ✓.
2. **test_region:** +0.005; CI lower bound −0.007 ≥ −0.02 ✓.
3. **"Better" claim:** needs ≥ +0.01 with CI > 0 ✘.

**→ ADOPT.** The learned fusion LF-1 replaces the val-searched weights as the project's fusion. It is **as good, not better**: it matches the searched fusion on both test sets with every weight learned from training data.

### What the model learned

| Taxon | Species | Doc 10 searched w | Learned share for Perch, a/(a+c) (median) | Perch's share of the score spread: doc 10 → learned |
|---|---|---|---|---|
| Birds | 304 | 0.5 | 0.74 | 0.42 → **0.73** |
| Frogs | 6 | 0.1 | 0.56 | 0.03 → **0.35** |
| Mammals | 11 | 0.7 | 1.00 | 0.51 → **1.00** |

*"Share of the score spread" corrects for Perch's logits and the head's logits being on different scales.*

1. **Learned from honest scores, the model trusts Perch more than the searched weights did, in every taxon.** For mammals it uses Perch alone. Doc 10's mammal weight (0.7) was picked on val, where our head looked strong on mammals (val 0.85). The learned model, which never saw val, did not trust the head there. On test, mammals are the one group where LF-1 is lower (0.315 vs 0.358). This rests on only 7 test species, 2 of them bats with no signal.
2. **The window gate (LF-2) learned something but did not help.** On average it favours Perch for birds and mammals (gate bias +1.0 / +1.3) and the head for frogs (−1.2). Its per-window variation does not transfer to test (−0.007). This matches doc 16: window context adds little on top of frozen Perch.
3. **The searched weights were partly fitted to val.** F0 leads by 0.017 on val, but on test the learned weights are level or slightly ahead.

### Detection after the unchanged calibration
*b18 was run unchanged on LF-1 via `src/b31_calibrate_learned_fusion.py`. The paired comparison is from `src/b24_pu_system_compare.py` (its "PU" slot holds LF-1 here). These numbers are reported only and do not decide.*

*Calibration picked the same settings as in doc 11: λ = 1 for the fusion, and the global threshold p ≥ 0.3 chosen on val.*

| test | doc 11 system (searched fusion + cal) | **learned fusion + cal** | Δ [95% CI] |
|---|---|---|---|
| cmAP | 0.582 | 0.583 | +0.001 [−0.011, +0.014] |
| target-species cmAP | 0.797 | 0.802 | +0.005 [−0.008, +0.017] |
| precision | 0.755 | **0.780** | |
| recall | 0.512 | **0.554** | |
| micro-F1* | 0.611 | **0.647** | +0.036 [−0.007, +0.086], P(>0) = 0.95 |
| top-1, single-species windows | 0.762 | **0.773** | [−0.007, +0.035] |
| empty-window false alarms | 19.0% | **17.9%** | |

| test_region | doc 11 | learned + cal | Δ [95% CI] |
|---|---|---|---|
| cmAP | 0.417 | **0.422** | +0.005 [−0.008, +0.022] |
| micro-F1* | **0.456** | 0.447 | [−0.032, +0.011] |
| precision / recall | **0.590 / 0.372** | 0.583 / 0.362 | |
| top-1 | **0.577** | 0.571 | [−0.028, +0.022] |
| empty-window false alarms | 26.1% | **24.5%** | |

\*F1 is over all informative species (b24). b18's own report gives test F1 0.642 vs 0.605 and test_region 0.447 vs 0.456.

On val, the learned system's F1 is slightly lower (0.739 vs 0.749), so these test gains were not chosen for.

**Reading:**
- On test, the learned fusion gives better detection on every measure: recall +0.04, precision +0.025, fewer false alarms. The F1 CI just includes 0 (P(>0) = 0.95).
- On test_region it is level: every difference is inside ±0.01, and the CIs include 0.
- With no rule on detection, we do not claim a detection gain. The project's system becomes **learned fusion (LF-1) + hierarchical Platt + p ≥ 0.3**. It matches or beats the doc 11 system and has no hand-searched fusion weights.

**Files:**
- Scripts: `src/b30_learned_fusion.py`, `src/b31_calibrate_learned_fusion.py`.
- Results:
  - `results/learned_fusion/`: scores, params, out-of-fold head logits, metrics;
  - `results/calibration_lf1/`;
  - `results/lf1_system_compare/`.
