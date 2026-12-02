# Splitting pilots: separate first, then let Perch listen (MixIT, frequency bands, time pieces)

*Plan and pass marks written 18 November 2026, **before** any run. Results are added below and the rule is not edited.*

## Question

Does Perch recognise species better if it also listens to **split versions** of each 5 s clip, not just the full clip? And which kind of split works best?

- **Track A (no learning, Google's 2022 recipe):** each species' score is the **max** over the full clip and its split pieces.
- **Track B (your idea, learned weights):** a small model with **learned per-species weights** combines the full-clip score and the split-piece scores.

Both are compared with the current system's fusion, LF-1 (doc 17).

## The three split types (fixed now)

| Code | Split | Pieces | Details |
|---|---|---|---|
| **FB** | Frequency bands | 4 | The full 5 s band-passed (4th-order Butterworth, zero-phase) to 60–2,000 / 2,000–4,000 / 4,000–8,000 / 8,000–15,900 Hz |
| **TP** | Time pieces | 3 | 2.5 s pieces starting at 0, 1.25, 2.5 s, each centred in 5 s of zeros |
| **MX** | Bird MixIT separation | 8 | Output channels of Google's bird MixIT model (8-source checkpoint) |

Every piece goes through the same frozen Perch ONNX with the team's `perch_normalize`.

**Per window and species**, from Perch logits mapped to our species exactly as in the saved `Perch_logits`:
- `Pmax` = max over the pieces;
- `Pmean` = mean over the pieces.

**MX depends on a feasibility check (S0):** the model must load and run here, the 8 channels must add back up to the input (signal-to-error ≥ 20 dB), and it must take ≤ 2 s per 5 s window. If S0 fails, MX is dropped and this is reported.

## Which windows

- All **val**, **test** and **test_region** windows.
- **Train:** all windows of **50% of train recordings**, chosen at random with seed 1404. This keeps compute to roughly one night. The learned combiner has only 5 weights per species, pulled toward taxon values, so half of train is enough.

## Track A (no fitting)

`P* = max(P_full, Pmax_x)` replaces the Perch score inside LF-1, with LF-1's weights unchanged: `s = a·P* + c·H + b`. One run per split type x.

## Track B (learned split-ensemble, "SE")

For each fused species j (has a Perch class and train positives):

`s_j = a_j·P_full + c_j·H + d_j·Pmax + e_j·Pmean + b_j`, with a, c, d, e ≥ 0.

- **Fitted on the train subset**, with balanced BCE as in LF-1. H = **out-of-fold** head scores (doc 17), so the head can't look better than it is.
- Weights are pulled toward taxon-shared values with penalty λ ∈ {0.01, 0.1, 1, 10}.
- Species with a Perch class but no train positives use their taxon's shared weights. Head-only species keep their head score.
- **Candidates:** SE-FB, SE-TP, SE-MX, and **SE-ALL** (max and mean features from every split type that ran).
- **Val picks one** (split type and λ) by val cmAP. No weight is fitted on val.
- At test time H = head A trained on all of train, as in LF-1.

## Measures

1. **cmAP** over all species, on test and test_region.
2. **Co-occurring species recall (CSR):** for windows with ≥ 2 labelled informative species, the share of those species that rank in the window's top |S|.
   - To compare species on one scale without calibration, each species' score is first turned into its percentile among that species' val scores (the same procedure for every model).
   - Test and test_region are pooled.

**CIs:** 95% paired bootstrap over recordings, 500 resamples, seed 1404. Every comparison is against LF-1.

## Decision rules

**Track B (the val pick)**
- **ADOPT** if:
  - test cmAP is up by **≥ +0.01** with the CI lower bound **> 0**;
  - test_region cmAP is not down by more than 0.01, with the CI lower bound ≥ −0.02.
- **"Helps with overlapping species"** may be claimed only if CSR is up by **≥ +0.02** with the CI lower bound **> 0**.
- **STOP** otherwise.

**Track A (each split type, nothing fitted, so each may be judged)**
- **PASS** if:
  - test cmAP is not down by more than 0.01;
  - CSR is up by **≥ +0.02** with the CI lower bound **> 0**.

**"Which method is best"** is answered by the Track B val pick. The others are reported but do not overturn it.

If anything is adopted, calibration and detection come in a later, separately pre-registered step. Nothing here changes the current system on its own.

## Reported (not deciding)
- cmAP by taxon.
- CSR by window type (`none` / `time_only` / `time_freq`).
- The learned weights d, e by taxon: how much each taxon trusts the pieces.
- Single-species windows: does splitting hurt there?

## Files
- `src/b41_split_scores.py`: per-window piece scores, sharded and resumable.
- `src/b42_split_ensemble.py`: Track A and Track B evaluation.
- `src/b43_mixit_s0.py`: MixIT feasibility check.
- Outputs: `results/splitting/`.

## Amendment before any MX run (18 November 2026)

The bird MixIT README says the checkpoints **expect 22.05 kHz input**. So for MX:
1. The 32 kHz window is resampled to 22.05 kHz (polyphase, 441/640).
2. It is separated into 8 channels.
3. Each channel is resampled back to 32 kHz for Perch.

**Consequence: the MX channels hold nothing above ~11 kHz.** High-pitched species (insects, some birds) can only be heard in the original. Track A keeps the original in the max, and Track B keeps P_full as an input, so this is covered by design. It is noted as a known limit of MX.

The S0 consistency check compares the channel sum with the 22.05 kHz input. Nothing else changes; FB and TP had started under the original plan and are not affected.

## S0 result and a timing note (18 November 2026, before any MX scoring)

`src/b43_mixit_s0.py`, run on 10 test windows that each have ≥ 2 species:
- **The model loads and runs.**
- **The channels add back up to the input exactly** (signal-to-error ≥ 126 dB), so the consistency check passes.
- Energy is usually concentrated in 1–3 channels.

**Speed failed the mark: 8.6 s per window vs ≤ 2 s.** But it was measured while the FB extraction was using all 8 CPU cores, which is not a fair test.

**Procedure, fixed now (before any MX scores exist):**
1. Re-time S0 once FB and TP finish, with the machine otherwise idle.
2. **If idle speed ≤ 2 s:** MX runs as planned (Track A and Track B).
3. **If idle speed > 2 s:** MX runs **Track A only, on test + test_region**. That is the "original pilot" (max over the original and the channels); it needs no train data. SE-MX is dropped from Track B, and SE-ALL uses FB + TP only.

This changes compute, not any pass mark.

## Amendment 2: control for refitting (18 November 2026, before any real Track B result)

**A dry run of the evaluation code on almost-empty split data showed a confound.** Refitting the combiner (P_full + H only) on the half train subset already gave val cmAP 0.533 vs LF-1's 0.524. So a Track B gain over LF-1 could come from *refitting*, not from *splitting*.

Added, fixed now:
- **Control SE-NONE:** the same model, solver, subset and λ grid, with **no split features**. It is never a val-pick candidate.
- **The "splitting helps" claim** (for any SE candidate, including the pick) now also requires: test cmAP − SE-NONE ≥ **+0.01** with the CI lower bound **> 0**, and CSR − SE-NONE ≥ **+0.02** with the CI lower bound **> 0**.
- **ADOPT** (vs LF-1) is unchanged as a *system* decision. If ADOPT passes but the split features don't beat SE-NONE, the write-up attributes the gain to refitting, not splitting.

## Results (run finished 18 November 2026; rules above applied unchanged)

**What ran:**
- FB and TP: full scope (val, test, test_region and the 50% train subset; coverage 100%).
- MX: the idle re-time gave **3.6 s per window** (> 2 s). So, by the fixed procedure, MX ran **Track A only, on test + test_region**, and SE-MX was dropped. SE-ALL = FB + TP.

### Track A (max over the full clip and its pieces; LF-1 weights unchanged)

| Split | Test cmAP (LF-1 0.583) | Δ test [95% CI] | Δ region | Δ CSR [95% CI] | Verdict |
|---|---|---|---|---|---|
| FB | 0.577 | −0.006 [−0.018, +0.015] | −0.007 | −0.010 [−0.024, +0.005] | **FAIL** |
| TP | 0.596 | +0.013 [−0.004, +0.027] | +0.009 | −0.009 [−0.031, +0.005] | **FAIL** |
| MX | 0.575 | −0.008 [−0.021, +0.018] | −0.022 | −0.046 [−0.082, −0.005] | **FAIL** |

None improves co-occurring-species recall, which was the reason for splitting. MixIT makes it significantly **worse** (−0.046, CI below 0). TP's +0.013 test cmAP is a reported lead only: its CI crosses 0 and it fails the CSR mark.

### Track B (learned split-ensemble)

Val cmAP (best λ per candidate): LF-1 0.524 · SE-NONE 0.533 · SE-FB 0.532 · **SE-TP 0.535 (λ = 0.1, the pick)** · SE-ALL 0.531.

| Model | Δ test vs LF-1 [CI] | Δ region vs LF-1 [CI] | Δ CSR vs LF-1 [CI] |
|---|---|---|---|
| **SE-TP (pick)** | +0.004 [−0.005, +0.014] | +0.014 [−0.003, +0.033] | +0.049 [+0.030, +0.068] |
| SE-NONE (control, no splits) | +0.005 [−0.004, +0.012] | +0.004 [−0.002, +0.013] | +0.053 [+0.033, +0.071] |
| SE-FB (reported) | −0.004 | +0.007 | +0.051 |
| SE-ALL (reported) | +0.006 | +0.020 | +0.051 |

**Pick vs SE-NONE:** test −0.001 [−0.004, +0.004], CSR −0.004 [−0.009, +0.002].

**Verdicts:**
- **ADOPT: no → STOP.** Test +0.004 is below the +0.01 mark and its CI includes 0.
- **"Helps with overlapping species": the CSR mark is met (+0.049, CI > 0)**, but by Amendment 2 this is **attributed to refitting, not splitting**: the control without any split features gets the same gain (+0.053).
- **"Splitting helps": no.** The pick does not beat SE-NONE on test or CSR. No other candidate does either.

**The learned weights agree.** Median weights on the time-piece features are near zero: Aves max 0.047 / mean 0.016; Amphibia 0.001 / 0.000; Mammalia 0.048 / 0.000. Compare P_full 0.79 (Aves) and H 1.24 (Amphibia). Given the choice, the combiner almost ignores the pieces.

### What it means

1. **Splitting the input does not help this system, in any of the three forms tried.** Perch on the full clip already captures what the pieces offer. Separation (MixIT) actively hurts the co-occurrence ranking, probably because its channels are band-limited to ~11 kHz and carry separation artefacts that Perch was not trained on.
2. **"Which method is best"** (the val pick) is SE-TP, but it is not better than simply refitting LF-1's combiner. So the honest answer is: **none of the split methods; the useful finding is the refit.**
3. **Side finding, worth its own pre-registered step:** refitting the LF-1 combiner on a 50% train subset with OOF heads (SE-NONE) raised CSR by +0.053 (CI +0.033 to +0.071) with test cmAP +0.005 and region +0.004. This was not a pre-registered candidate for adoption here, so it is **not adopted** now. If pursued, it needs its own plan (full train, calibration and detection re-checked).
4. Nothing in the current system changes.

Outputs: `results/splitting/eval/metrics.json`, `eval/run.log`, `progress.log`, `s0_idle/s0.json`.
