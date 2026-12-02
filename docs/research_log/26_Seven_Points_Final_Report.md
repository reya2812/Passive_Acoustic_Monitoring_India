# PAM India: the 7 supervisor-meeting points, done (final report)

*18 November 2026. This covers all work done on the 7 action points from the supervisor meeting (docs 15–25). Each point lists: what was asked, what we did, the results, and what it means going forward. Every experiment had its pass mark written down **before** it ran (marked "pre-registered"). Splits, test data and Perch were never changed.*

## At a glance

| # | Meeting point | Verdict | Key number | Docs |
|---|---|---|---|---|
| 1 | Learnable / context-dependent calibration | **Calibration: STOP. Learned fusion: ADOPTED.** | Learned fusion + calibration: test F1 0.611 → **0.647**, with no hand-set weights | 16, 17 |
| 2 | Family-wise and class-wise metrics | **Done** (refreshed to the current system) | 63% of misses are in species we already rank well | 15, `results/breakdown_lf1/` |
| 3 | Same-species overlap (DETR angle) | **Done. Crop pilot: NARROW** | Same-species overlap in labels: 1 real case in test. Time-frequency crop separates co-occurring species: +0.16 / +0.23 (test / val) | 15, 23, 24, `data/derived/call_level/` |
| 4 | Nicer tables | **Done** | `results/breakdown_lf1/tables.md` | 15 |
| 5 | Context-aware modelling | **STOP (promising)** | Context across neighbouring windows: +0.02 cmAP on all 3 sets, CI includes 0 | 16, 17, 19 |
| 6 | FFT / audio-signature inputs | **FAIL (audible), AVOID (bats)** | FFT features: −0.005 cmAP. No usable bat signal in the 32 kHz copies. | 21, 22, 25 |
| 7 | Literature review (AST, PaSST, PANNs, BEATs, HTS-AT, DETR …) | **Done** | 3 reviews: spectrogram methods, bats, crop-then-classify | 18, 21, 24 |

**The project system now:** **learned fusion LF-1 (Perch + head A, per-species weights learned on train) + hierarchical Platt calibration + global threshold p ≥ 0.3.**

| Test | Before the meeting (doc 11) | **Now** |
|---|---|---|
| cmAP | 0.582 | 0.583 |
| Precision / recall | 0.755 / 0.512 | **0.780 / 0.554** |
| Micro-F1 | 0.611 | **0.647** (+0.036 [−0.007, +0.086]) |
| Top-1, single-species windows | 0.762 | **0.773** |
| Empty-window false alarms | 19.0% | **17.9%** |
| test_region cmAP / F1 | 0.417 / 0.456 | 0.422 / 0.447 (level) |

---

## Point 1: learnable / context-dependent calibration

**Asked:** replace the single global threshold with a learned, context-dependent calibration.

**What we did:**
1. **Doc 16, pre-registered.** Five calibration variants, all fitted on val with 2-fold cross-fitting:
   - V0: global p ≥ 0.3;
   - V1: per-species thresholds, shrunk toward the global one;
   - V2: one threshold per group;
   - V3: species traits + window context;
   - V4: window context only.

   Pass mark: test F1 +0.02 with the CI above 0.
2. **Your feedback:** tuning until the score looks good is redundant; the *fusion weights* must be learned. So doc 17 (pre-registered) replaced the val-searched fusion weights with **per-species weights learned on train** (LF-1), using out-of-fold head scores.
3. **Coverage audit (18 Nov).** For the 18 species that are ranked well but missed, do honest train scores rank them well?

**Results:**

| | Result | Verdict |
|---|---|---|
| Best calibration variant on val (V4, context) | test F1 −0.015 [−0.033, +0.006] | **STOP** |
| Best variant on test (V1) | +0.006 [−0.003, +0.017] | Far below +0.02 |
| Learned fusion LF-1 vs searched weights | cmAP +0.001 [−0.011, +0.014]; test_region +0.005 | **ADOPTED** (as good, with no hand-set weights) |
| LF-1 + calibration vs old system | F1 0.611 → 0.647, P 0.755 → 0.780, R 0.512 → 0.554 | Better on test, level on test_region |

Two diagnostics:
- **The head is near-perfect on its own training windows but not on unseen ones:** cmAP 0.979 in-sample vs 0.380 out-of-fold. That is why the earlier stacking attempt failed, and why fusion weights must be learned from out-of-fold scores.
- **What the learned weights say:** the model trusts Perch more than the searched weights did. Perch's share: birds 0.42 → 0.73, frogs 0.03 → 0.35, mammals 0.51 → 1.00.

**What it means:**
- **Calibration can't fix the recall gap, because the gap is a data problem.** 16 of the 18 well-ranked but missed species have **zero val positives**.
- **The coverage audit:**
  - only 5 of those species rank well on honest train scores (64 of 293 missed windows);
  - 8 rank poorly even on train;
  - 4 have no training data at all.
- **The method now stands on learned weights.** That is the defensible claim.

**Going forward:**
- Get val / recalibration examples for the missed species, or a fully labelled test set.
- Calibrating on honest train scores could recover at most the 5 species (small).

## Point 2: family-wise and class-wise metrics

**Asked:** break results down by family and species, not just overall.

**What we did:**
- Doc 15 (b25 → b28): AP, precision, recall and F1 per species, family and taxon, with bootstrap CIs over recordings.
- **Re-run on 18 Nov on the current system.**

**Results (current system, test):**

| Taxon | Species | Macro AP [CI] | Perch alone | P | R | F1 |
|---|---|---|---|---|---|---|
| Birds | 68 | 0.626 [0.58, 0.72] | 0.610 | 0.89 | 0.46 | 0.61 |
| Frogs | 7 | 0.497 [0.42, 0.75] | 0.346 (3 spp) | 0.61 | **0.76** | **0.68** |
| Mammals | 7 | 0.315 [0.17, 0.41] | 0.414 (5 spp) | 0.93 | 0.87 | 0.90 |
| test_region birds | 47 | 0.422 [0.40, 0.54] | 0.418 | 0.60 | 0.36 | 0.45 |

**What it means:**
1. **The main problem is the threshold, not the ranking.** 583 of 922 test misses (63%) are in species with AP ≥ 0.7. 16 species rank well but are rarely detected; 13 of them are never detected.
2. **Frogs gained most** from learned fusion: F1 0.47 → 0.68.
3. **Mammals' low macro AP is the 2 bats** (AP 0.005, no training data). On the 5 mammals Perch knows, the system scores 0.44 vs Perch's 0.41.
4. **Per-species numbers are fragile.** 49 of 83 test species occur in a single test recording. AP is barely related to the amount of training data (Spearman ρ 0.07).

**Going forward:** data coverage (more recordings per species, val coverage), not modelling, is the main lever.

## Point 3: overlap between calls of the same species (the DETR angle)

**Asked:** can a DETR-style model separate overlapping calls, especially of the same species?

**What we did:**
1. **Label audit** (doc 15): measured how often calls overlap, using the team's 0.05 s rule.
2. **Clean call-level set** (`src/b38`, `data/derived/call_level/`): removed the 236 outer "bout" boxes that enclose individual call boxes. 36,145 call-level boxes remain.

   | Call-level boxes | Train | Val | Test | test_region |
   |---|---|---|---|---|
   | Birds (100% with frequency bounds) | 14,999 | 1,718 | 1,505 | 628 |
   | Frogs (frequency bounds: 41% / 76% / 2%) | 10,190 | 2,403 | 3,450 | 0 |
   | Mammals | 611 | 73 | 98 | 0 |
3. **Data check:** most recordings contain many calls, and often many of one species. 25% of test bird windows have ≥ 2 calls of the same species, but **in sequence, not overlapping**.
4. **Literature reviews** (docs 18, 24) on detectors for spectrograms (DETR, RF-DETR, YOLO, SEDT, Voxaboxen) and on crop-then-classify.
5. **Oracle crop-naming pilot** (doc 23, pre-registered, amended before running). Each human-drawn call is cropped, run through frozen Perch + LF-1, and compared with the whole-window score.
   - G1: does cropping keep naming accuracy?
   - G2: does it pick the right one of the co-occurring species?
   - Then a pre-registered confirmation on val.

**Results:**
- **Same-species simultaneous calls barely exist in our labels:** 83 of 84 "overlaps" in test / test_region are bout boxes around call boxes. **1 real case.**
- **Crop pilot:**

| Crop | Set | G1 naming Δ vs window | G2 picking the right co-occurring species, Δ | Verdict |
|---|---|---|---|---|
| V2 in context, −20 dB (test primary) | test + region | +0.020 ✓ | +0.039 ✘ (needed +0.10) | **NARROW** |
| V3 repeated crop (val primary) | val | −0.076 ✘ | +0.275 ✓ | Confirmation failed → stays **NARROW** |
| V5 band-limited (time + frequency crop), reported | test + region | −0.023 | **+0.157** [+0.095, +0.226] | Meets both marks |
| V5 band-limited, reported | val | +0.047 | **+0.225** [+0.078, +0.301] | Meets both marks |
| V5 where species overlap in time only | test / val | — | **+0.45 / +0.27** | |
| V0 centred window (no isolation) | both | ~0 | ~0 | Re-centring alone does nothing |

**What it means:**
- **The DETR "same-species overlap" story cannot be tested or claimed on these labels.**
- **What the data supports:**
  - finding and counting individual calls;
  - separating *different* species that call close together.
- **Frozen Perch can name single cropped calls about as well as whole windows** (G1 holds), except calls under 0.5 s.
- **Separating co-occurring species needs isolation in time *and* frequency.** The band-limited crop met both pass marks on two independent sets. Time-only crops did not.
  - This favours **time-frequency box detectors** (YOLO / DETR) over time segmentation.
  - But it is a lead found among several variants, so it is **not yet a claim**.

**Going forward:**
1. A new pre-registered study with the band-limited crop as primary, driven by an **automatic** time-frequency detector (YOLO-nano class-agnostic pilot on bird spectrograms, trained on the 14,999 train call boxes), evaluated with real cmAP.
2. A small fully labelled set to measure detector precision.

## Point 4: nicer tables

**Done:**
- Fixed-decimal markdown tables by taxon and family, a "ranked well but missed" list, and a full species appendix (`src/b28`).
- Re-generated for the current system: **`results/breakdown_lf1/tables.md`**.
- Every doc since 15 uses the same table style.

**Not done (by your choice):** the Nov 16 deck still shows the old system.

## Point 5: context-aware modelling

**Asked:** use context to improve predictions.

**What we did** (three pre-registered tests):

| Kind of context | Doc | Result |
|---|---|---|
| Within the window: loudness, chorus size, rank in window (calibration V4) | 16 | test F1 −0.015 |
| Within the window: embedding-gated fusion (LF-2) | 17 | cmAP −0.007 |
| **Across windows: neighbouring windows + recording max / mean, weights learned per species on train** | 19 | **+0.020 test [−0.010, +0.043]; +0.017 test_region; +0.018 val** |

**Verdict:** STOP. The pass mark needed the test CI above 0.

**What it means:**
- Context *within* a 5 s window adds nothing on top of frozen Perch.
- Context *across* windows (the same species keeps calling) gives the **most consistent gain we've found**: the same +0.02 on three independent sets. But test (152 recordings) is too small to prove it.
- What the model learned: a bird is more likely here if it also scores high next door and elsewhere in the recording.
- Known weak spots, recorded but not fixed after seeing test:
  - groups with 1–2 species got extreme weights;
  - recordings with < 5 windows get slightly worse.

**Going forward:**
- A version 2 with the three fixes and **test + test_region pooled** (281 recordings) as the primary test, written down before running.
- Disclose it as a second iteration.

## Point 6: FFT / audio-signature inputs

**Asked:** would FFT-based inputs help, in particular for bats?

**What we did:**
1. **Bats** (docs 21, 22):
   - Data check: the 31 ultrasonic recordings are test only; 8 have bat boxes; the copies we hold are 32 kHz.
   - Literature review on bat detection.
   - Pre-registered pilot P0: is there bat energy in the 11–16 kHz band of the 32 kHz copies?
2. **Audible taxa** (doc 25, pre-registered):
   - 192 linear-frequency FFT summary features per window (64 × 250 Hz bands, gain-invariant);
   - head A vs head A + FFT.

**Results:**

| Test | Result | Verdict |
|---|---|---|
| Bat energy inside vs outside boxes (8 recordings) | −1.6 to +0.2 dB; 0 of 8 at ≥ 3 dB | **AVOID** |
| Head A + FFT vs head A, test cmAP | −0.005 [−0.030, +0.013]; test_region +0.008 | **FAIL** |
| FFT features alone | cmAP 0.07 (frogs 0.27) | Weak on their own |

**What it means:**
- **Perch's mel front end loses no species information that a linear FFT summary recovers.**
- **The 32 kHz copies keep only faint traces of the low-frequency edge of bat pulses, buried in steady 11–16 kHz noise.** (Both test bat species do have some call energy below 16 kHz.)
- **Bats need the 384 / 312.5 kHz originals, which exist, plus training data.** All bat recordings are in test.

**Going forward:**
- Send the team the questions in doc 21 §7: the originals, how the boxes were drawn, and what the 23 box-free ultrasonic recordings contain.
- With the originals: zero-shot BatDetect2 + a downsampling-loss study. Otherwise bats stay future work.

## Point 7: literature review

**Done, in three parts:**

| Doc | Covers | Main takeaways for us |
|---|---|---|
| 18 | Spectrogram-as-image methods: PANNs, AST, PaSST, HTS-AT, BEATs, BirdSet, AudioProtoPNet; detectors (DETR on beluga calls, RF-DETR / YOLO on birds, SEDT, YOHO, BatDetect2); PCEN, MixIT; BirdCLEF context models; prototype networks | General-audio transformers lose to Perch-style bird models on birds (BirdSet) → don't swap Perch. Detection on spectrograms is feasible for our birds (all boxes have frequency bounds). Context across windows is a known BirdCLEF technique → tested in doc 19. |
| 21 | Bat detection: commercial tools, random forests, BatDetect2, foundation models, Indian call libraries | Detectors transfer between regions better than species labels; no peer-reviewed Indian deep learning bat detector exists; our two test species have known call frequencies (~18 vs ~30 kHz). |
| 24 | Crop-then-classify across bioacoustics, speech (diarization, cascades) and sound event detection | Two-stage systems often win. Short segments embed poorly. Avoid zero padding. The detector caps everything. Time crops can't split simultaneous calls → the band-limited crop variant, which did best. |

---

## What we learned overall

1. **Val doesn't predict test well on this split.** It happened in docs 13, 16, 17 and 23. Pass marks fixed before each run kept us from over-claiming.
2. **The limits are data, not method:**
   - species missing from val;
   - single-recording species;
   - labels that cover only the target species;
   - bats with no training data;
   - few frequency bounds for frogs.
3. **Frozen Perch is hard to beat by adding modules on top.** Heads, gates, FFT features and calibration tricks all failed. What helped was **using Perch better**:
   - learned fusion that trusts Perch more;
   - context across windows (promising);
   - isolating calls in time and frequency (promising).
4. **Negative results are reported with reasons:**
   - calibration;
   - context within the window;
   - the window gate;
   - FFT features;
   - bats;
   - the crop primaries.

## Going forward (needs a team / supervisor decision)

| Priority | Next step | Builds on | Needs |
|---|---|---|---|
| 1 | Band-limited crop with an automatic time-frequency detector (YOLO-nano pilot on bird call boxes), pre-registered | Point 3 | CPU pilot; GPU for DETR proper |
| 2 | Temporal context v2, test + test_region pooled, pre-registered | Point 5 | Nothing; cheap |
| 3 | Val / recalibration recordings for the missed species, or a small fully labelled test set | Points 1, 2, 3 | Annotation time / team decision (splits are frozen) |
| 4 | Full-band bat originals + answers on the bat boxes | Point 6 | Team |
| 5 | Update the Nov 16 deck to the current system | Reporting | Your go-ahead |

## Index of files

| Point | Docs | Code | Results / data |
|---|---|---|---|
| 1 | 16, 17 | b29, b30, b31, b24 | results/calibration_v2, learned_fusion, calibration_lf1, lf1_system_compare |
| 2, 4 | 15 | b25–b28 | results/breakdown_lf1 (current), results/breakdown (old system) |
| 3 | 15, 23, 24 | b26, b27, b37, b38 | results/overlap, crop_naming, crop_naming_val; data/derived/call_level |
| 5 | 16, 17, 19 | b29, b30, b32 | results/temporal_context |
| 6 | 21, 22, 25 | b33, b39, b40 | results/bat_pilots, fft_pilot |
| 7 | 18, 21, 24 | — | — |
| Summaries | 20 (interim), **26 (this)** | | |
