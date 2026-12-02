# Crop-naming pilot: can frozen Perch name individual calls better than whole windows?

*Plan written 18 November 2026, **before** any run. Pass marks are fixed here and are not edited after results come in.*

## The idea being tested

Today the system scores each 5 s window as a whole, so two species in one window share the same score vector. The idea is to **cut out each call, run frozen Perch (+ LF-1) on that crop, and name each call separately.**
- This can only help when calls happen at **different times**.
- Truly simultaneous calls end up in the same crop, so it is not source separation.

This pilot is the **oracle** step: crops come from the human-drawn boxes. If even perfect crops don't help, an automatic detector is not worth building.

## How our multi-species windows look (checked, team's `overlap_type`)

| Split | Windows | Windows with ≥ 2 labelled species | Calls at different times (`none`) | Time overlap only | Time + frequency overlap |
|---|---|---|---|---|---|
| test | 2,756 | 416 | 81 | 74 | 261 |
| test_region | 773 | 81 | **58** | 13 | 9 |

- **test_region:** mostly calls at different times. That is the idea's best case.
- **test:** most multi-species windows have overlapping boxes. Some of that is inflated by long bout and squirrel boxes (doc 15), but crops there will often contain both species.

**Bird boxes available** (outer bout boxes removed): 1,505 test + 628 test_region. Median length 1.44 s (10–90%: 0.46–4.16 s); 7% are longer than 5 s.

## Why cmAP is NOT used here

Oracle crops only exist where a labelled call exists. Scoring windows from oracle crops would give every empty window a zero score, so the result would come from the labels, not the model.

The suggestion to "aggregate crop predictions and compare cmAP" is therefore **invalid for the oracle**. It only becomes valid with an automatic detector. This pilot measures **naming**, call by call.

## Method (`src/b37_crop_naming.py`)

**Unit:** one bird box (call) in test or test_region. It is assigned to the evaluation window (5 s grid) that contains its centre.

**Crop (primary, fixed now):**
1. Take the box with ±0.25 s margin, from the 32 kHz audio.
2. Centre it in a 5 s buffer, padded with zeros. Boxes longer than 5 s use their central 5 s.
3. Apply the team's `perch_normalize`, the same input step as for every cached window.

**Scores:** frozen Perch ONNX (the same model file) gives embedding + logits.
- **Primary score = LF-1:** `a·P + c·H + b`, with H = head A applied to the crop's embedding (same standardisation and weights as `results/team_baselines/heads.npz`).
- Perch-only and head-only species keep their single score, as in doc 17.
- Perch logits are mapped to our species exactly as in the saved `Perch_logits`.
- **Window score** (the baseline): the cached LF-1 score of the window.

**Candidates:** informative species only (seen in train, or with a Perch class), as in all detection metrics.

## Decision measures and pass marks

**G1: does cropping break Perch?** (no competition)
- **On:** boxes in windows with exactly 1 labelled species. Test and test_region are pooled.
- **Measure:** top-1 accuracy, i.e. the box's species is the highest-scoring informative species. Crop vs window.
- **Pass:** crop − window **≥ −0.05**, and the 95% CI lower bound **≥ −0.10**. Cropping may cost a little, not a lot.

**G2: does cropping tell co-occurring species apart?** (the claimed benefit)
- **On:** boxes in windows with ≥ 2 labelled species and `overlap_type == none` (calls at different times). Test and test_region are pooled.
- **Measure:** among the species labelled in that window, is the box's own species the highest-scoring one?
  - The window baseline gives every box in the window the same answer, so it can be right for only one species per window.
  - Crops can be right for each call.
- **Pass:** crop − window **≥ +0.10**, with the 95% CI lower bound **> 0**.

**CIs:** paired bootstrap over recordings, 500 resamples, seed 1404.

## Decision (fixed now)

| G1 | G2 | Decision | Meaning |
|---|---|---|---|
| PASS | PASS | **GO** | Crops let Perch name co-occurring calls. Next: an automatic call finder (energy-based first, YOLO later), evaluated with real cmAP. |
| PASS | FAIL | **NARROW** | Perch can name crops, but it doesn't separate species better. Detect-then-name is only worth it for counting / locating calls, not species accuracy. Not pursued before the viva. |
| FAIL | any | **NO-GO** | Perch can't name short crops. Drop detect-then-name with frozen Perch. |

## Reported but not deciding
- G2 on `time_only` and `time_freq` windows, where crops will contain both species. Expected to help less; this tests the simultaneous-call limit directly.
- G1 / G2 by crop length: < 0.5 s, 0.5–1.5 s, > 1.5 s.
- Perch-only scores instead of LF-1.
- Two other crop styles:
  - **V2:** the full 5 s window kept, with audio outside the box turned down by 20 dB, so the background stays natural;
  - **V3:** the crop repeated to fill 5 s.
- Test and test_region separately.
- Mammal boxes (98 in test). Frogs excluded: their boxes are 0.04 s pulses, too short to crop meaningfully.

## What this pilot cannot show
- Anything about automatic segmentation. The crops use human boxes.
- Anything about simultaneous same-species calls (1 real case in test).
- Anything about precision, because labels cover only the target species.

## Cost
- About 1 h of code.
- About 2,100 crops × 3 styles × ~0.1–0.2 s of Perch on CPU ≈ 15–30 min of compute. Everything else is cached.

Nothing here changes the project system or its reported numbers.

**Files:** `src/b37_crop_naming.py` → `results/crop_naming/` (`crops.csv`, `metrics.json`, `run.log`).

## Amendments, 18 November 2026 (before any run, following the literature review in doc 24)

These replace the matching parts above. **Nothing had been run when they were written.**

1. **Primary crop changes to "in-context" (V2).** Take the 5 s centred on the box centre (shifted to stay inside the recording). Audio outside [t0 − 0.25 s, t1 + 0.25 s] is turned down by 20 dB (× 0.1).
   - Why: Perch was trained on 5 s field audio, and the literature prefers real context or repetition to zero padding.
   - **Zero-padding becomes variant V1**, reported only.
2. **New baseline V0, the centred window:** the same 5 s centred on the call, with nothing turned down. It shows how much of any gain comes just from *where the call sits*, not from cropping.
3. **New variant V5, band-limited:** V2, then band-pass filtered to the box's [f_low − 200 Hz, f_high + 200 Hz] (4th-order Butterworth, zero-phase). Reported on all window types, and especially `time_only` windows (calls overlapping in time but not frequency).
4. **New variant V6:** the average of the V2 crop score and the window score (no extra inference). Reported only.
5. **G1 now uses boxes ≥ 0.5 s only.** Shorter boxes are reported separately (diarization evidence: very short segments embed poorly).
6. **Audio source:** the same cached 32 kHz files and the same team loader (`load_mono_32k`) that produced the window features, so crops and windows see identical audio.
7. **The decision table is unchanged**, judged on V2 (primary). Interpretation note, fixed now: if G2 passes but V0 reaches at least 80% of V2's gain, the write-up says the benefit comes mostly from **re-centring on the call**, not from suppressing the context.

## Results

*(added after the run)*

*Run 18 November 2026, `src/b37_crop_naming.py`, as amended above. Sanity check passed: the pipeline reproduces the cached Perch logits. 2,135 boxes scored (birds + mammals, test + test_region).*

### Decision on the primary crop (V2: in context, outside turned down 20 dB)

| | Boxes (recordings) | Window | **V2 crop** | Δ [95% CI] | Pass mark | |
|---|---|---|---|---|---|---|
| **G1** top-1, single-species windows, boxes ≥ 0.5 s | 833 (210) | 0.637 | **0.658** | +0.020 [−0.004, +0.045] | ≥ −0.05, lower bound ≥ −0.10 | ✓ |
| **G2** picks the right one of the co-occurring species (calls at different times) | 280 (48) | 0.536 | **0.575** | +0.039 [+0.005, +0.079] | ≥ +0.10, lower bound > 0 | ✘ |

**→ NARROW** (per the table): Perch names in-context crops at least as well as whole windows, but the primary crop does not separate co-occurring species by the required +0.10.

### Reported variants (not deciding)

| Crop | G1 Δ vs window [CI] | G2 Δ vs window [CI] | G2, time-only overlap | G2, time + frequency overlap |
|---|---|---|---|---|
| V0 centred window, nothing turned down | +0.028 [+0.003, +0.053] | +0.007 [−0.026, +0.045] | +0.021 | +0.002 |
| **V2 in context −20 dB (primary)** | +0.020 | +0.039 | +0.068 | +0.014 |
| V1 zero-padded crop | −0.047 [−0.080, −0.014] | **+0.321 [+0.253, +0.383]** | — | — |
| V3 repeated crop | −0.014 [−0.048, +0.014] | **+0.311 [+0.248, +0.370]** | — | — |
| V5 band-limited (V2 + band-pass) | −0.023 [−0.061, +0.012] | +0.157 [+0.095, +0.226] | **+0.450** [+0.353, +0.529] | +0.167 [+0.076, +0.333] |
| V6 mean of V2 and window | +0.036 [+0.019, +0.058] | +0.025 [+0.000, +0.051] | — | — |

Other reported results:
- **G1 by box length:** < 0.5 s −0.029; 0.5–1.5 s +0.019; > 1.5 s +0.022.
- **By split:** test G1 +0.033, G2 +0.033; test_region G1 −0.004, G2 +0.046.
- **Mammals** (38 boxes): top-1 +0.026.

### Reading
1. **Cropping does not break Perch.** Naming holds or improves slightly (G1). The diarization concern was right only for calls under 0.5 s.
2. **Re-centring alone does nothing for separating species** (V0 +0.007). Isolation is what matters.
3. **The primary −20 dB crop isolated too little.** Fully isolating the call (zero-padded or repeated) improved picking the right one of the co-occurring species by about **+0.31**, at a small naming cost (−0.01 to −0.05). The band-limited crop gave **+0.45 where species overlap in time but not frequency**. That is direct evidence that time-frequency boxes beat time-only crops when calls overlap.
4. **These variant results were noticed after looking at test**, so they cannot overturn the pre-set decision. They do justify a confirmation on independent data (below).

### Confirmation on val (rule written 18 November 2026, after the test results above and before this run)

- **Why val:** val recordings were not used in the pilot above, and the crop method has no fitted parameters, so val is fresh data for this question.
- **Primary: V3 (repeated crop).** Chosen over V1 because its naming cost on test was smaller. V1 and V5 are reported.
- **Same measures and pass marks as above:**
  - G1 (boxes ≥ 0.5 s): Δ ≥ −0.05, lower bound ≥ −0.10;
  - G2 (calls at different times): Δ ≥ +0.10, lower bound > 0.
  - Bootstrap over val recordings.
- **GO** if both pass on val; otherwise the decision stays NARROW.

### Confirmation on val: results (`results/crop_naming_val/`, 1,709 boxes, 57 recordings)

| val | Boxes (recordings) | Window | **V3 repeated (primary)** | Δ [95% CI] | |
|---|---|---|---|---|---|
| G1 naming, boxes ≥ 0.5 s | 1,257 (57) | 0.840 | 0.765 | **−0.076 [−0.129, −0.029]** | ✘ (needs ≥ −0.05, lower bound ≥ −0.10) |
| G2 picks the right co-occurring species | 40 (11) | 0.675 | 0.950 | +0.275 [+0.103, +0.375] | ✓ |

**→ The confirmation fails (G1), so the decision stays NARROW.** The repeated crop costs too much naming accuracy on val, mostly for 0.5–1.5 s calls (−0.079).

**Reported variants on val (not deciding):**

| Crop | G1 Δ [CI] | G2 Δ [CI] | G2, time-only overlap |
|---|---|---|---|
| V0 centred window | −0.002 [−0.013, +0.011] | 0.000 | −0.037 |
| V2 in context −20 dB | +0.004 [−0.009, +0.018] | +0.075 [0.000, +0.127] | −0.009 |
| V1 zero-padded | +0.010 [−0.013, +0.037] | +0.275 [+0.162, +0.369] | — |
| **V5 band-limited** | **+0.047 [+0.017, +0.090]** | **+0.225 [+0.078, +0.301]** | **+0.266 [+0.143, +0.407]** |
| V6 mean of V2 and window | +0.013 | +0.025 | — |

### Overall conclusion for point 3
1. **By the rules: NARROW.** The test primary (V2) isolated too little. The val primary (V3) cost too much naming accuracy. Detect-then-name is *not* adopted, and no claim of better species separation is made from these pilots.
2. **The most promising lead: the band-limited crop (V5).** It was a named, reported variant in both runs, and it met *both* pass marks on *both* independent sets:

   | | G1 naming Δ | G2 co-occurring species Δ |
   |---|---|---|
   | test + test_region | −0.023 [−0.061, +0.012] | +0.157 [+0.095, +0.226] |
   | val | +0.047 [+0.017, +0.090] | +0.225 [+0.078, +0.301] |

   Where species overlap in time but not frequency, it helped most: +0.45 on test, +0.27 on val. **But this was found by looking across several variants**, so it is a hypothesis for the next pre-registered study (V5 as primary, with an automatic time-frequency detector), not a result.
3. **What we can say now:**
   - With oracle boxes, frozen Perch can name individual calls about as well as whole windows (G1 holds for V2 and V5).
   - Separating co-occurring species needs real isolation in **time and frequency**: boxes, not time crops.
   - That supports the DETR / YOLO time-frequency box direction (doc 18) over simple time segmentation.
   - Calls shorter than 0.5 s are named worse when cropped.
