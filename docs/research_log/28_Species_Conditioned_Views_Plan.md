# Species-conditioned views: can Perch find the call itself, without the oracle box?

*Plan and pass marks written 18 November 2026, **before** any run. Results are added at the end; the rules are not edited.*

## Why this, and why it is different from doc 27

- **Doc 27:** fixed splits (4 bands, 3 time pieces, MixIT) gave Perch nothing new. The learned combiner put near-zero weight on them.
- **Doc 23, the one positive signal:** the band-limited crop **V5** (−20 dB outside the call box, band-passed to the box's frequency range) helped Perch pick the right one of several co-occurring species.
  - Test G2: +0.157. Val G2: +0.225.
  - Time-only overlap: +0.45 on test, +0.27 on val.
  - **But V5 used the annotated box (an oracle).** It was found by looking across variants, so it was logged as a lead, not a claim.

**This pilot asks the open question directly:** does the V5 gain survive when the region is chosen **automatically, separately for each candidate species**, with no annotation?

Each view is built for one species j, so different species get different regions. That is the difference from doc 27, where every clip was split the same way.

## Method (fixed now)

**1. Species profiles** (from **train** boxes only: species-level, frequency-annotated, f_high < 16 kHz):
- Band: [10th percentile of f_low − 200 Hz, 90th percentile of f_high + 200 Hz].
- Call length L_j: median box duration, clipped to [0.5, 3.0] s.
- Species need ≥ 5 such boxes; 227 of 362 species qualify. **Other species get no view and keep their original score.**

**2. Candidates:** per window, the top **K = 5** species by LF-1 score that have a profile.

**3. Views:** for each window and candidate j:
- **SC (primary), time + frequency.**
  - Band-pass the window to j's band (4th-order Butterworth, zero-phase).
  - Take the energy envelope in 50 ms frames, smoothed over L_j.
  - Pick the L_j-long segment with the most in-band energy.
  - Build the view exactly as V5: −20 dB outside the segment, then band-pass.
  - No annotation is used at any point.
- **SB (reported), frequency only.** The window band-passed to j's band, with no time selection. This tests whether a gain needs the time localisation, or whether a species-tailored band is enough (FB, the nearest fixed version, failed).

**4. Scoring:**
- Each view goes through the same frozen Perch ONNX with `perch_normalize`.
- Only candidate j's mapped logit is read from its own view (`P_view_j`).
- `P* = max(P_full, P_view_j)` for candidates, `P_full` otherwise.
- `P*` goes into LF-1 with its weights unchanged. **Nothing is fitted**, so there is no refit confound.

**5. Stacked on the refit (secondary):** the same `P*` inside SE-NONE's weights (doc 27's control, refit deterministically). This answers whether it adds anything beyond refitting.

**Compute:** about 2 views × 5 candidates per window.
- Val: about 79k Perch calls.
- Test + test_region: about 35k calls.
- Estimate: about 3 h in total, using doc 27's measured throughput.
- No train windows are needed.

## Stages and decision rules

**Measures, as in doc 27:**
- cmAP over all species, on all windows. This is what catches false alarms: the max can only raise scores, including for absent species.
- CSR: per-species percentile of val scores; windows with ≥ 2 labelled informative species.
- 95% paired bootstrap over recordings, 500 resamples, seed 1404.

**S0. Can candidates reach the misses?** (no Perch; minutes)
- On val, take the labelled species in ≥ 2-species windows that LF-1 currently misses (not in the window's top-|S|).
- Count the share that are within the top-5 candidates and have a profile.
- **If under 40%: STOP.** Re-scoring candidates cannot reach most misses.

**S1. Val (SC, Track A vs LF-1). Gate to test:**
- val CSR Δ ≥ **+0.02** with the CI lower bound **> 0**;
- val cmAP not down by more than **0.01**.
- **If either fails: STOP** and report. Test is not run.

**S2. Test (once):**
- **PASS** if:
  - pooled test + test_region CSR Δ vs LF-1 ≥ **+0.02**, CI lower bound **> 0**;
  - test cmAP not down by more than **0.01**;
  - test_region cmAP not down by more than **0.01**, CI lower bound ≥ −0.02.
- **"Adds to refit"** may be claimed only if SE-NONE + SC beats SE-NONE by CSR ≥ **+0.02** (CI > 0), with test cmAP not down by more than 0.01.
- **"Time localisation matters"** may be claimed only if SC beats SB on CSR, with CI > 0.

If SC PASSES, the next step (separately pre-registered) is a learned version: a per-taxon trust weight for `P_view`, fitted on train. Nothing here changes the current system.

## Reported (not deciding)
- CSR by window type, especially `time_only` (current recall 0.29 on test vs 0.52 on clean windows, doc 15).
- **False-alarm check:** the mean change in score for absent candidates vs present candidates.
- **Localisation accuracy:** for present candidates with a box, the time overlap (IoU) of the chosen segment with the box. This shows how far the automatic choice is from V5's oracle.
- Results by taxon.

## What I expect (written before running)

More likely to fail than pass:
1. Fixed bands and time pieces both failed.
2. The max raises absent species too.
3. In noisy field audio, "loudest in band" may pick the masker rather than the quiet species, especially in time + frequency overlaps.

A clean failure is still a useful viva result: it shows the V5 gain depends on knowing where the call is, which points to a detector as the missing piece.

## Not in this pilot
- **Learnable time-frequency attention over Perch's spatial embeddings** (`[16, 4, 1536]` per window). This is genuinely different but needs re-extraction (about 6 GB) and a trained model. It is a post-viva direction.
- **Novelty:** class-conditioned extraction and second-stage re-scoring exist in the literature (for example target-sound extraction conditioned on a class label; detect-then-verify cascades). At most, the claim is an applied one (species-conditioned views for a frozen bird model on Indian PAM data), and only if it passes.

## Amendment 1 (18 November 2026, before any code or run): localisation safeguards

Added after a review of the plan. It makes the method more careful and adds one cheap stop before Perch is run. No pass mark is loosened.

**Method changes (frozen now; built from train only):**
1. **Band floor.** If a species' band (percentiles + 200 Hz margin, as above) is narrower than **1 kHz**, it is widened symmetrically to 1 kHz. This protects harmonics and frequency-modulated calls.
2. **Segment = strongest continuous stretch, with context.**
   - The in-band energy is computed in 50 ms frames and smoothed with a moving average of length L_j.
   - The segment is centred on the maximum of the smoothed curve, so a single loud click can't win on its own.
   - **0.25 s of context** is added on each side, the same margin V5 used. The segment is clipped to the window.
3. **A bad crop can't replace a good score.** `max(P_full, P_view)` already keeps the original whenever the crop scores lower. Accepting a crop "only if it raises the candidate's score" is the same thing, so nothing more is added. No crop choice uses val or test labels.

**New stage L0: does the crop land on the call?** (train windows only; no Perch; minutes)
- **Windows:** train windows where a candidate species is present and has a box.
- **Hit:** the chosen segment overlaps one of that species' boxes in time.
- **Chance level:** a random L_j-long segment in the same window.
- **Gate:** hit rate ≥ **0.50** and ≥ chance **+ 0.15**, overall and on windows with ≥ 2 species. **If it fails: STOP before any Perch run.** Any revision of the heuristic may use train only; val and test stay untouched.
- **Reported:** results by taxon (birds, frogs, mammals).
- **A figure of 40 crops** (stratified by taxon, half from ≥ 2-species windows) shows the spectrogram, the chosen segment and the true boxes. It is for a by-eye check before S1.

**S0, now also reported by taxon and by window type** (`none` / `time_only` / `time_freq`). The 40% stop rule is unchanged.

**False alarms: a deciding guard at S1 and S2.**
- At the system threshold p ≥ 0.3, applied to the new fused scores with LF-1's hierarchical Platt calibration unchanged:
  - **micro-F1 not down by more than 0.01**;
  - **the empty-window false-alarm rate** (share of windows with no labels where any species is ≥ 0.3) **not up by more than 0.02**.
- Precision and recall are reported.

**Three-way comparison, unchanged:** LF-1 vs SB (frequency only) vs SC (time + frequency).

**Order:** L0 → S0 → S1 (val) → S2 (test, once). Every stage can stop the run.

## Files (to write)
- `src/b44_species_views.py`: profiles, candidates, SC/SB views, Perch scores; sharded and resumable.
- `src/b45_species_views_eval.py`: S0, S1, S2 and the reported tables.
- Outputs: `results/species_views/`.

## Implementation notes (fixed before any Perch view score was looked at)
- **Candidate ranking:** "top K by LF-1 score" means the per-species percentile of val LF-1 scores, the same ranking CSR uses. Raw LF-1 logits are not comparable across species.
- **Profiles: 216 species, not 227.** The count drops because species also need a Perch class (a view score needs one) and outer bouts are excluded.
- **SE-NONE is refitted deterministically** with doc 27's code and λ = 0.1 (picked there on val).
- **The S1 → S2 run is chained in `results/species_views/run_s1_s2.sh`.** Test is scored and evaluated only if S1 says GO. Nothing is edited in between.
- **Smoke test (40 val windows):** 1.06 s per window (10 Perch inputs each, 8 threads). View scores are on the same scale as P_full. The SC view is lower than P_full on average (−0.43); SB is about equal (−0.04).

## Results so far (18 November 2026)

### L0: does the crop land on the call? **PASS**

Train windows; present candidates with a box. 216 profiled species.

| Sample | n | Hit | Chance | Hit − chance | Mark |
|---|---|---|---|---|---|
| Overall | 4,000 | 0.913 | 0.691 | **+0.222** | ≥ 0.50 and ≥ +0.15 ✓ |
| ≥ 2-species windows | 3,000 | 0.850 | 0.681 | **+0.169** | ✓ (narrowly) |

By taxon:

| Taxon | Hit − chance, overall | Hit − chance, ≥ 2 species (n) |
|---|---|---|
| Frogs | +0.43 | +0.27 (53) |
| Birds | +0.20 | +0.17 (2,936) |
| Mammals | +0.13 | +0.10 (11) |

By overlap type (≥ 2 species): `none` +0.18, `time_only` +0.20, `time_freq` +0.13.

**Honest reading:**
- Chance is high (0.69) because annotated boxes cover much of a typical window (bouts). So "overlaps a box" is a lenient test.
- The crop is clearly better than random, but the margin over chance on overlapping windows is modest.
- Figure: `results/species_views/l0_crops.png` (40 crops). Most crops sit on the right call. Visible failures:
  - low-frequency bands (wolf, some frogs) grab background noise;
  - in dense frog choruses the crop can land on a neighbouring call.

### S0: can candidates reach the misses? **PASS (narrowly)**

Val, 227 windows with ≥ 2 informative species; 405 species currently missed (not in top-|S|).

| | Missed | Has a profile | In top-5 candidates |
|---|---|---|---|
| **All** | 405 | 0.86 | **0.44** (mark ≥ 0.40) |
| Birds | 322 | 1.00 | 0.51 |
| Frogs | 74 | **0.23** | **0.14** |
| Mammals | 9 | 1.00 | 0.67 |
| `time_only` | 143 | 0.99 | **0.59** |
| `time_freq` | 144 | 0.92 | 0.43 |
| `none` | 116 | 0.62 | 0.28 |

**Reading:**
- The method can reach at most ~44% of current misses, and ~59% in time-only overlap, which is the target weak spot.
- **Frogs are mostly out of scope:** few frog species have tight frequency annotations (most frog boxes run to 16 kHz), so they get no profile.
- So any gain will come almost entirely from birds.


**Evaluation-code fix (found in the smoke test, before any real view score existed):**
- In S2, CSR percentiles were referenced to LF-1's val scores instead of each model's own val scores. This gave SE-NONE a spurious CSR of −0.114.
- S2 now builds every model on val as well, and requires full val views.
- The smoke rerun reproduces doc 27 exactly: SE-NONE test cmAP 0.588, CSR +0.053; LF-1 test F1 0.642, empty-window false alarms 0.179.
- Detection metrics are not reported for SE-NONE models: LF-1's Platt calibration does not apply to their score scale. No decision used them.

### S1: val, species-conditioned views → **STOP** (test not run)

Run 14:35–16:28 IST, 18 November 2026. View coverage: 100% of 7,882 val windows. The rules were applied unchanged.

| Model (val) | cmAP | Δ CSR vs LF-1 [95% CI] | micro-F1 | Empty-window false alarms |
|---|---|---|---|---|
| LF-1 | 0.524 | — | 0.724 | 0.179 |
| **SC** (time + frequency, primary) | **0.519** | **+0.007 [−0.006, +0.020]** | 0.721 | 0.189 |
| SB (frequency only) | 0.521 | −0.003 [−0.017, +0.011] | 0.720 | 0.191 |
| SE-NONE (refit, no views) | 0.533 | +0.120 [+0.092, +0.146] | n/a | n/a |
| SE-NONE + SC | 0.527 | +0.124 [+0.093, +0.156] | n/a | n/a |

**Gate:**
- CSR +0.007 is below the +0.02 mark, and its CI includes 0 → **STOP**.
- cmAP (−0.005) and both false-alarm guards would have passed, but the main mark failed.
- By the pre-registered rule, **test was not scored or evaluated.**

**Reported:**
- **SC by window type (CSR Δ):**
  - `time_only` **+0.030 [0.000, +0.048]**;
  - `none` −0.008;
  - `time_freq` −0.006.
  - The only sign of life is the targeted weak spot, and it is borderline.
- **SC vs SB:** CSR +0.010 [+0.000, +0.019]. Picking the time stretch is slightly better than the band alone, but both are about zero against LF-1.
- **On top of the refit:** SE-NONE + SC vs SE-NONE gives CSR +0.004 [−0.010, +0.020] and val cmAP −0.006. It adds nothing.
- **Localisation works:** in 95% of val cases (1,096) where a candidate is present with a box, the crop overlaps that species' box.
- **But the views raise absent species as much as present ones:**
  - SC mean score gain is +0.107 when present vs **+0.157 when absent**; the share raised is 31% vs 33%.
  - SB: +0.154 vs +0.164.
  - Mammal val cmAP falls from 0.730 to 0.693.

### What it means

1. **The crop finds the call (95%), but Perch's score on the crop doesn't separate present from absent species any better than the full clip.** Band-limiting and suppressing context makes most candidates look a bit more plausible, whether or not they are there.
2. **Why V5 looked good in doc 23:** that test asked "which of these species is in *this annotated box*?" A call was known to be there. Here no call is known, and the view must also not raise species that are absent. That second requirement is what fails.
3. **Together with doc 27, the conclusion for the viva is clear:**
   - frozen Perch on the full 5 s clip already uses what the splits, bands, separation and species-specific crops offer;
   - gains in ranking co-occurring species come from **re-weighting the scores we already have** (the refit control: CSR +0.053 on test, +0.120 on val), not from feeding Perch new views.
4. **What would be needed to go further** (post-viva, not planned here): a model that is *trained* to say whether a species is present in a crop, with negatives. That is the attention / detector direction, not a fixed rule on top of frozen Perch.

Outputs: `results/species_views/eval/s1.json`, `s1.log`, `l0.json`, `s0.json`, `l0_crops.png`, `scores/`.
