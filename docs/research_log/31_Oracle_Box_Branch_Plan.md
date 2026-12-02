# 31 — Step 1: the two-branch system with perfect (human) boxes

Written 2026-11-26, **before any result was computed**. The rules below are fixed and will not be edited after results.

## Question

If we had a perfect call detector, would adding a "per-call" branch to the current system (LF-1) improve it?

The human boxes stand in for the perfect detector. A real detector can only do worse, so:
- if this does not help, the detector is not worth building;
- if it does help, the gain is the ceiling the detector has to approach.

## What is built

For each 5 s grid window (same windows, labels and splits as always):

1. **Whole-clip branch** = the existing inputs: Perch logits `P` and Head A `H` (out-of-fold on train, as in LF-1).
2. **Per-call branch**: for every call-level box in the window (`window_boxes.csv` ∩ `boxes_call_level.csv`; outer bout boxes excluded), make one Perch input and keep the vocab-mapped Perch logits. Two versions:
   - **SIL (professor's version)**: the same 5 s grid window (same timeline as the whole-clip branch). Audio outside the box's time span ±0.25 s is set to **silence** (zeros). If the box has annotated frequency bounds, band-pass to [f_low − 200, f_high + 200] Hz.
   - **V5 (the version behind the 39% → 84% result, doc 23)**: 5 s centred on the box, audio outside the box ±0.25 s turned down 20 dB, band-passed as above.
   - Per window and species: `Bmax` = max over the window's boxes, `Bmean` = mean over boxes.
   - Windows with no boxes: `Bmax = Bmean = P` (no call found → fall back to the whole clip).
3. **Combine with learned weights**, per species: `s = a·P + c·H + d·Bmax + e·Bmean + b`, weights ≥ 0, balanced BCE on the train subset (50% of train recordings, seed 1404, as doc 27), shrunk to group-pooled weights with strength λ ∈ {0.01, 0.1, 1, 10}. Same code path as doc 27 Track B (b42).
4. **Control (NONE)**: the same refit without the box features. Doc 27 showed a refit alone can add ~+0.05 CSR, so the box branch is judged **against this control**, and LF-1 is reported alongside.

Val picks one candidate (SIL, V5 or BOTH) × λ by val macro AP. Test is run once.

## Measures (test; test_region reported separately)

- **Ranking**: macro AP (cmAP), bootstrap over recordings (500, seed 1404).
- **CSR** (co-occurring species recall): windows with ≥ 2 labelled informative species, test + test_region pooled, per-species percentile-of-val scores (as doc 27). Also split by overlap type.

## Decision rule (pre-registered)

Comparison = val pick minus the NONE control.

- **GO** (build the detector): test cmAP diff ≥ +0.02 with CI lower bound > 0, **or** CSR diff ≥ +0.05 with CI lower bound > 0; **and** test_region cmAP diff ≥ −0.01.
- **WEAK**: a gain with CI lower bound > 0 on cmAP or CSR, but below the GO sizes (or test_region fails). This means a real detector will probably lose most of it. The team decides.
- **STOP**: no gain with CI lower bound > 0. Do not build the detector for this purpose.

## Known optimism (why GO is not proof)

People only drew boxes for the species they were looking for. A real detector would also fire on unlabelled species and noise, adding false alarms, and would miss calls. This test has none of those errors, so it is an upper bound.

## Out of scope

- The detector itself.
- Specialised bird, frog and mammal models.
- The transformer head.
- F1 after calibration (only if GO).

## Files

- `src/b46_box_scores.py` computes the per-call Perch scores.
- `src/b47_oracle_eval.py` does the fit and evaluation.
- Outputs go to `results/oracle_boxes/`.
