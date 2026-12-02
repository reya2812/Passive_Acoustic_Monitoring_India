# Temporal context across neighbouring windows (meeting point 5, review doc 18 item 1)

*Plan and decision rule written 17 November 2026, **before** any run. Results are added below and the rule is not edited.*

## Why

- **The current system scores each 5 s window on its own.** It is LF-1 (doc 17) + hierarchical Platt + p ≥ 0.3.
- **Docs 16 and 17 found within-window context adds little.** Window loudness, chorus size and an embedding gate were all tried.
- **Context *across* windows is untested here.** A species calling in the windows next to this one, or elsewhere in the recording, makes it more likely in this window.
- **The literature uses it.** BirdCLEF+ 2026 systems run a sequence model or a smoothing kernel over consecutive Perch-window scores (doc 18 §5).

## How the windows are laid out (checked before writing)

- **val / test / test_region:** every window is kept, back to back at a 5 s hop (team config `eval_hop_s: 5.0`). Median recording length is 12 / 7 / 6 windows.
- **train:** windows use a 2.5 s hop, and only 20% of call-free windows are kept (`empty_window_frac: 0.2`).
  - To match the evaluation layout, the context model is fitted only on train windows whose start is a multiple of 5 s.
  - **Known bias:** on train, a neighbour window is missing more often when it is empty. The model may learn a slightly different neighbour relation than holds on test. Test decides, so this can only hurt the result, not inflate it.

## Method (`src/b32_temporal_context.py`)

**Base score `s`:** the LF-1 logit for every species, including the Perch-only and head-only columns.
- On train it is built honestly: the out-of-fold head logits (doc 17, `H_oof_train.npy`) are put through the LF-1 weights. Otherwise the head would look near-perfect on its own training windows.
- On val and test it is LF-1's saved score.

**Context features** for species j in window t of a recording. Only scores are used, never labels, so this is available at deployment for whole recordings.

| Feature | Definition | If missing |
|---|---|---|
| `nb` | max of s_j over the windows starting 5 s before and after | s_j(t) |
| `rmax` | max of s_j over all *other* windows of the recording | s_j(t) |
| `rmean` | mean of s_j over all other windows of the recording | s_j(t) |

**Model:** `s'_j(t) = θ0·s + θ1·nb + θ2·rmax + θ3·rmean + γ`. Balanced BCE as in LF-1 (each species' positives and negatives weigh ½ each), fitted on train, L-BFGS.

| | Name | Parameters |
|---|---|---|
| T1 | Group-shared temporal kernel | One θ per group (taxon × score source: fused / Perch-only / head-only). Perch-only species have no train positives, so they use their taxon's fused-group θ. For per-species AP only the ratios θ1/θ0, θ2/θ0 and θ3/θ0 matter, so this transfer is scale-safe. |
| T2 | Per-species kernel | θ per species (species with train positives), shrunk to its group's θ with penalty λ ∈ {0.01, 0.1, 1, 10}. Others use T1. |

**Val** is used only to pick between T1 and T2(λ) by val cmAP. No weight is fitted on val.

**Primary metric:** cmAP. Context changes rankings, so cmAP measures it directly, and calibration cannot change it.

## Decision rule

Against LF-1 (the current fusion), with a 95% paired bootstrap CI (500 resamples over recordings, seed 1404):

- **ADOPT** the val-picked context model if:
  1. test cmAP is up by **≥ +0.01** with the CI lower bound **> 0**; **and**
  2. test_region cmAP is **not down by more than 0.01**, with the CI lower bound **≥ −0.02**.
- **STOP** otherwise. LF-1 stays, and context is reported as a negative result.

It adds a model stage, so it must *improve*, not just match.

**If adopted:**
- b18 calibration is rerun unchanged on the new scores.
- Detection (F1, precision, recall, top-1, empty-window false alarms) is compared with the LF-1 system via b24.
- These numbers are reported only and do not decide.

**Also reported (not deciding):**
- cmAP by taxon;
- cmAP on windows from recordings with ≥ 5 windows vs < 5;
- the learned θ by group.

## Results

*(added after the run)*

*Run 17 November 2026 with `src/b32_temporal_context.py`. The code was not changed after the rule above was written.*

**Inputs.** The context model was fitted on 18,754 train windows on the 5 s grid (out of 37,144). On these windows the honest base score (head out-of-fold) has cmAP 0.600.

### Selection on val

| | val cmAP |
|---|---|
| LF-1 (no context) | 0.524 |
| T1, group-shared kernel | 0.539 |
| T2, per-species, λ = 0.01 / **0.1** / 1 / 10 | 0.538 / **0.542** / 0.540 / 0.540 |

The pick is **T2, λ = 0.1**.

### Test (decides)

| cmAP | LF-1 | T1 | **T2 λ 0.1 (pick)** |
|---|---|---|---|
| **test** | 0.583 | 0.603 | **0.603** |
| pick − LF-1 [95% CI] | | +0.020 [−0.010, +0.040], P(>0) 0.85 | **+0.020 [−0.010, +0.043], P(>0) 0.88** |
| test birds / frogs / mammals | 0.626 / 0.497 / 0.315 | 0.647 / 0.491 / 0.352 | 0.646 / 0.509 / 0.353 |
| test, recordings ≥ 5 windows / < 5 | 0.565 / 0.825 | 0.587 / 0.820 | 0.587 / 0.829 |
| **test_region** | 0.422 | 0.442 | **0.439** |
| pick − LF-1 [95% CI] | | +0.021 [−0.002, +0.039], P(>0) 0.96 | **+0.017 [−0.007, +0.037], P(>0) 0.90** |

### Against the rule (pick = T2, λ 0.1)
1. **Test cmAP:** +0.020 is above the +0.01 mark, but the CI lower bound is −0.010, not > 0 ✘.
2. **test_region:** +0.017; lower bound −0.007 ≥ −0.02 ✓.

**→ STOP.** LF-1 stays the project's fusion. Because the rule failed, the calibration and detection step was not run (the plan runs it only if adopted).

### Reading
- **This is the most consistent gain so far, but it is not proven.** Context raised cmAP by about +0.02 on all three evaluation sets: val +0.018, test +0.020, test_region +0.017. The gains came on recordings with ≥ 5 windows, where context exists. Each CI still includes 0, because test has only 152 recordings and 49 of its species appear in a single recording.
- **What the model learned (median per-species weights, birds):** 1.12·s + 0.28·neighbours + 0.39·recording max + 0.31·recording mean.
  - A bird is rated higher when it also scores high nearby and elsewhere in the same recording.
  - Mammals lean most on neighbours (0.92) and get a negative weight on the recording mean. A squirrel scoring high everywhere in a recording counts for less in any one window.
- **Weak spots found:**
  1. Groups with 1–2 species (head-only birds, mammals and insects) got extreme weights (|θ| up to 3,000 for the single-species group). These are effectively unregularised per-species fits.
  2. Val mammals dropped 0.73 → 0.47.
  3. On recordings with < 5 windows, val cmAP dropped 0.98 → 0.91. When a recording has no other windows, the features fall back to s, so the score scale differs between short and long recordings.

  None of these were fixed after seeing test.
- **The honest next step is not to tweak and re-test on the same test set.** If the team wants to pursue context, write a new rule that fixes the three weak spots *before* running:
  - group-only weights for groups with < 5 species;
  - an explicit "has context" indicator;
  - a fixed scale for missing context.

  Then judge it on test and test_region together, or on the fully labelled set (plan 5.3). Or accept the result as "promising, not significant" in the report.

**Files:** `src/b32_temporal_context.py`, `results/temporal_context/` (`scores.npz` CTX, `metrics.json`, `run.log`).
