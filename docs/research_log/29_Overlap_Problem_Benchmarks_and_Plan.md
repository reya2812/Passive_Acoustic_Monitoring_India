# Overlapping calls in PAM India: the problem, what we did, every benchmark, and the plan

*19 November 2026. A single reference for the overlap question. It brings together docs 15, 17, 23, 26, 27 and 28. Every number here comes from a saved results file (listed in the appendix). Pass marks were written before each run and were never edited afterwards.*

---

## 1. The problem

**Setting.**
- The system listens to passive acoustic recordings from India (IEN Type A data) in **5-second windows**.
- For each window it says which of **362 species** (birds, frogs, mammals, a few others) are calling.
- It is multi-label: a window can contain several species, or none.

**Current system (doc 17, "LF-1"):**
1. **Perch 2.0** is Google's bird-sound model, kept frozen. It gives a score for each species it knows.
2. **Head A** is our own small classifier, trained on Perch's internal features. It gives a score for every species seen in training.
3. **Learned fusion:** for each species, `score = a·Perch + c·Head + b`. The weights are learned on train, using the head's out-of-fold scores so it can't look better than it is.
4. **Hierarchical Platt calibration** turns scores into probabilities (fitted on val).
5. A species is **detected if p ≥ 0.3**.

**The problem in one sentence:** when two species call at the same moment, the quieter one is often missed.

- Detection recall is **0.59** on windows where calls don't overlap.
- It is **0.30** where different species overlap **in time but at different pitches** ("time-only overlap"). That is about half.
- On the regional test set it falls from **0.40 to 0.15**.

**Why it matters:** windows with overlap are where biodiversity is richest. A monitor that loses the second species undercounts species richness exactly where it matters.

**What makes it hard:**
- Perch scores the whole window at once, so all species in the window share one input.
- Labels are **"target species only"** (100% of train windows): annotators boxed the species they were targeting, so some other calls have no box.
- Overlapping windows are rare. Test has **83 time-only windows** (16 in test_region), so confidence intervals are wide.

---

## 2. Data and evaluation conventions (apply to every number below)

| Item | Value |
|---|---|
| Splits | train / val / test / test_region, fixed by the team. Never regenerated; val and test never augmented |
| Windows | 5 s, 32 kHz mono. Eval splits use every window on a 5 s grid |
| Test sizes | test 2,756 windows; test_region 773; val 7,882 |
| Species | 362. "Informative" = seen in train **or** has a Perch class. Detection metrics use informative species |
| Overlap type | The team's `overlap_type` per window: `none`, `time_only`, `time_freq`, `same_class_only`, `empty` (overlap = boxes of different species overlapping by > 0.05 s) |
| Confidence intervals | 95% **paired bootstrap over recordings** (windows from the same recording are resampled together), 500 resamples, seed 1404 |
| Pre-registration | Every experiment's pass mark is written in its doc before it runs, and never edited after |

**Caveat on `time_freq`:** on test, 163 of the 285 `time_freq` windows are birds with squirrels. Squirrel boxes span about 2–16 kHz, so they "overlap" any bird. Squirrels are detected 95% of the time, which makes this group look easier than real same-pitch overlap.

---

## 3. The metrics, and what each says about overlap

| Metric | How it is computed | What it tells us | Used in |
|---|---|---|---|
| **cmAP** (class-mean average precision) | For each species with ≥ 1 positive in the split, compute AP of its scores over all windows. Average across species | How well each species' scores rank windows that contain it above windows that don't. No threshold. **Penalises false alarms** in any window | Overall system quality; guard that a change doesn't hurt elsewhere |
| **Precision / recall / micro-F1** at p ≥ 0.3 | Count detections over all (window, informative species) pairs: TP, FP, FN pooled. F1 = 2TP / (2TP + FP + FN) | What a user of the deployed system sees | System headline; guards in doc 28 |
| **Empty-window false-alarm rate** | Share of windows with **no** labels where any species reaches p ≥ 0.3 | False alarms on silence or noise | Guard in doc 28 |
| **Slice recall by overlap type** | Positives inside a slice (e.g. `time_only` windows) vs all negatives of the split. Recall = share of those positives detected at p ≥ 0.3 | **The direct "are we missing species in overlap" number** | Section 4.2 |
| **CSR** (co-occurring species recall) | Windows with ≥ 2 labelled informative species. Each species' score is turned into its **percentile among that species' val scores**, so species are comparable without calibration. With S = the labelled species, CSR = share of S in the window's top-\|S\| percentiles. Test + test_region pooled | Whether the system **ranks the co-present species above the absent ones** within a busy window. Threshold-free; isolates ranking from calibration | Docs 27, 28 |
| **G1 naming** (doc 23) | One annotated call box in a single-species window. Is the box's species the top-scoring informative species? | Can Perch still name a cut-out call (does cropping break it)? | Doc 23 |
| **G2 co-occurring naming** (doc 23) | One annotated call box in a window with ≥ 2 labelled species. Among the labelled species, is the box's own species top? Primary = calls at **different times** (`none`); also reported on `time_only` / `time_freq` | **If we knew where each call is, could Perch tell co-present species apart?** The window baseline gives every call the same answer, so it can be right for only one species per window | Doc 23 |
| **L0 hit rate** (doc 28) | For a present candidate with a box: does the automatically chosen segment overlap that species' box in time? Compared with a random segment of the same length | Does an automatic crop land on the real call? | Doc 28 |
| **S0 reach** (doc 28) | Of the species the system currently misses in ≥ 2-species val windows, the share that are among its top-5 candidates | Upper limit for any "re-check the top candidates" method | Doc 28 |
| **Call-level recall** (proposed, not yet computed) | Share of individual annotated calls found by a detector, by overlap type | The missing measure: does a detector find the quiet call? | Section 7 |

**How they relate:**
- **Slice recall** is the symptom: species missed in overlap.
- **CSR** asks whether the cause is *ranking*: the co-present species aren't ranked above the absent ones.
- **G2** asks whether *knowing where the call is* would fix it.
- **cmAP, F1 and the empty-window rate** are guards, so a fix for overlap can't buy recall with false alarms elsewhere.

---

## 4. Benchmarks: the current system

### 4.1 Overall (test)

| | test | test_region |
|---|---|---|
| cmAP | 0.583 | 0.422 |
| Precision / recall at p ≥ 0.3 | 0.780 / 0.546 | 0.583 / 0.362 |
| Micro-F1 | 0.642 | 0.447 |
| Empty-window false alarms | 17.9% | 24.5% |
| val cmAP | 0.524 | |

*F1 and recall are from the calibration run (`results/calibration_lf1`), reproduced exactly in docs 27–28. Doc 26 lists F1 0.647 / R 0.554 from doc 17's evaluation run; the 0.005 gap is between scripts and is not yet reconciled.*

**By taxon (test, macro AP):**

| Taxon | Species | AP | Perch alone | Head alone | P / R / F1 |
|---|---|---|---|---|---|
| Birds | 68 | 0.626 | 0.610 | 0.444 | 0.89 / 0.46 / 0.61 |
| Frogs | 7 | 0.497 | 0.346 | 0.491 | 0.61 / 0.76 / 0.68 |
| Mammals | 7 | 0.315 | 0.414 | 0.402 | 0.93 / 0.87 / 0.90 |

**Where misses come from (doc 26):**
- 63% of the 922 test misses are in species with AP ≥ 0.7. Those are ranked well but fall below the threshold.
- Of the 18 species that rank well but are missed, 16 have **zero val positives**, so calibration (fitted on val) can't fix them.

### 4.2 Overlap: detection recall by overlap type (p ≥ 0.3)

Positives inside the slice vs all negatives of the split.

| Overlap type | **System (LF-1)** test | test_region | Head A alone, test | Perch alone, test* |
|---|---|---|---|---|
| none | **0.594** | 0.398 | 0.568 | 0.172 |
| **time_only** | **0.298** | **0.147** | 0.122 | 0.155 |
| time_freq | 0.507 | 0.263 | 0.231 | 0.468 |
| same_class_only | 0.902 | 0.212 | 0.927 | 0.000 |

*Perch-alone rows count species without a Perch class as misses, so compare only within that column.

**Reading:**
- **Time-only overlap halves recall** on both test sets.
- Fusion already roughly doubles time-only recall compared with either source alone (0.30 vs 0.12 and 0.16).
- Window level on the older doc 11 system (doc 15) shows the same pattern: test 0.29 vs 0.52; test_region 0.15 vs 0.41.

### 4.3 Overlap: ranking of co-present species (CSR)

Test + test_region pooled; 497 windows from 70 recordings.

| Window type | Windows | **LF-1 CSR** |
|---|---|---|
| All ≥ 2-species | 497 | **0.354** |
| none (different times) | 139 | 0.348 |
| time_only | 87 | 0.372 |
| time_freq | 270 | 0.352 |

**Reading:**
- Only about a third of co-present species are ranked in the window's top slots.
- **Ranking is equally poor whether or not calls overlap.**
- So the extra time-only loss in 4.2 is about scores falling below the threshold, not about ranking.

### 4.4 Overlap: can Perch name a call if it knows where it is? (doc 23, true boxes)

**Baseline:** window-level G2 (calls at different times) = **0.536** on test + test_region (280 calls, 48 recordings), and **0.675** on val (40 calls, 11 recordings).

| Crop of the true box | G1 naming Δ (test / val) | G2 Δ (test / val) | **G2 Δ, time-only overlap** (test / val) |
|---|---|---|---|
| V0 re-centred window | +0.028 / −0.002 | +0.007 / 0.000 | +0.021 / −0.037 |
| V2 outside the box −20 dB | +0.020 / +0.004 | +0.039 / +0.075 | +0.068 / −0.009 |
| V1 zero-padded crop | −0.047 / +0.010 | +0.321 / +0.275 | — |
| V3 repeated crop | −0.014 / −0.076 | +0.311 / +0.275 | — |
| **V5 band-limited (time + pitch)** | −0.023 / **+0.047** | **+0.157 / +0.225** | **+0.450 / +0.266** |

**Reading:**
- **With the true call box, isolating the call in time *and* pitch lets Perch pick the right co-present species far more often.** On time-only overlap the gain is +0.45 on test and +0.27 on val.
- Re-centring alone (V0) does nothing.
- The pre-registered decision was **NARROW**: the primary crops failed a mark on test (V2) and on val (V3).
- V5 met both marks on both sets, but it was a reported variant, so it is a **lead and the ceiling for a detector**, not a claim.
- Calls shorter than 0.5 s are named worse when cropped.

### 4.5 Same-species overlap (doc 15; the DETR question)

| | Pairs | Recall | True species ranked 1st |
|---|---|---|---|
| test, one call | 1,295 | 0.49 | 0.51 |
| test, repeated calls, no overlap | 719 | 0.53 | 0.67 |
| test, overlap in time and frequency | 26 | 0.89 | 0.85 |
| test, overlap in time only | **1** | 1.00 | 1.00 |

**Reading:**
- Our test sets **cannot measure separating two animals of the same species**. There is one genuine case in test and none in test_region; most "overlaps" are nested bout boxes.
- A presence score also cannot count calls: the median Spearman ρ between probability and number of calls is 0.09 on test.

---

## 5. What we have done (chronological)

| Doc | Work | Verdict | Key number |
|---|---|---|---|
| 15 | Breakdown by taxon / family / species / overlap; same-species overlap audit | Done | Time-only recall 0.29 vs 0.52 (doc 11 system) |
| 16 | Learnable / context-dependent calibration (5 variants, pre-registered) | STOP | Best on val: test F1 −0.015 |
| 17 | Learned fusion LF-1 (per-species weights, out-of-fold head) | **ADOPTED** | F1 0.611 → 0.647 (doc 17 run); no hand-set weights |
| 19 | Temporal context from neighbouring windows | STOP (promising) | test +0.020 [−0.010, +0.043] |
| 21–22 | Bat detection review + pilot P0 | AVOID | Bat band energy −1.6 to +0.2 dB; 0 of 8 recordings usable at 32 kHz |
| 23 | Crop-then-name with true boxes | NARROW, V5 lead | Section 4.4 |
| 25 | FFT / audio-signature features | FAIL | A + FFT − A: −0.005 [−0.030, +0.013] |
| **27** | **Splitting pilots: bands, time pieces, MixIT; max vs learned weights** | **STOP; splitting doesn't help** | Section 6.1 |
| **28** | **Species-conditioned crops (automatic V5)** | **STOP at val** | Section 6.2 |

---

## 6. Benchmarks: the overlap experiments

### 6.1 Doc 27: splitting the window before Perch

**Method:**
- **Three split types:**
  - **FB:** 4 frequency bands (60–2k, 2–4k, 4–8k, 8–15.9k Hz);
  - **TP:** 3 time pieces of 2.5 s;
  - **MX:** 8 channels from Google's bird MixIT separation model, run at 22.05 kHz, so nothing above ~11 kHz.
- Each piece goes through frozen Perch. Per species: max and mean over the pieces.
- **Track A:** take the higher of the full-clip and best-piece score inside LF-1, with nothing refitted.
- **Track B:** learned weights `a·P + c·H + d·Pmax + e·Pmean + b` (non-negative, pulled toward taxon values), fitted on half of train with out-of-fold heads. Val picks the split type and λ.
- **Control SE-NONE:** the same refit with **no split features**. It was added before the results, after a dry run showed that refitting alone moves the scores.

**Track A** (Δ vs LF-1; pass mark: test cmAP not down > 0.01 AND CSR ≥ +0.02 with CI > 0):

| Split | Test cmAP Δ [CI] | Region Δ | CSR Δ [CI] | Verdict |
|---|---|---|---|---|
| FB | −0.006 [−0.018, +0.015] | −0.007 | −0.010 [−0.024, +0.005] | FAIL |
| TP | +0.013 [−0.004, +0.027] | +0.009 | −0.009 [−0.031, +0.005] | FAIL |
| MX | −0.008 [−0.021, +0.018] | −0.022 | **−0.046 [−0.082, −0.005]** | FAIL (worse) |

**Track B:**

| Model | Test cmAP Δ vs LF-1 [CI] | Region Δ [CI] | CSR Δ vs LF-1 [CI] |
|---|---|---|---|
| SE-TP (val pick) | +0.004 [−0.005, +0.014] | +0.014 [−0.003, +0.033] | +0.049 [+0.030, +0.068] |
| **SE-NONE (control)** | +0.005 [−0.004, +0.012] | +0.004 [−0.002, +0.013] | **+0.053 [+0.033, +0.071]** |

- Pick vs control: test −0.001 [−0.004, +0.004]; CSR −0.004 [−0.009, +0.002].
- **"Splitting helps": no. ADOPT: no** (test +0.004 is below +0.01).
- The learned piece weights are about 0; for example, birds put weight 0.05 on the best piece vs 0.79 on the full clip.
- **The CSR gain is entirely from refitting.**

### 6.2 Doc 28: species-conditioned crops

**Method:**
- For each window, take the top-5 candidate species (by LF-1 percentile).
- For each candidate, use **its** typical pitch band and call length from train boxes:
  - band = 10th percentile of low pitch − 200 Hz to 90th percentile of high pitch + 200 Hz, with at least 1 kHz;
  - 216 species qualify.
- Find the strongest in-band stretch of that length, add 0.25 s each side, turn down everything outside by 20 dB, and band-pass. This is V5 with an automatic box.
- Perch rescores that candidate. Take the higher of the full-clip and crop scores inside LF-1, with nothing refitted.
- Stages, each able to stop the run: **L0** (train) → **S0** (val) → **S1** (val gate) → S2 (test, once).

| Stage | Result | Mark | Verdict |
|---|---|---|---|
| L0 crop hits the call box, all / ≥ 2 species | 0.913 / 0.850 (chance 0.691 / 0.681) | ≥ 0.50 and chance + 0.15 | PASS (narrow on ≥ 2 species: +0.169) |
| S0 missed species within the top-5 | 0.44 (birds 0.51, **frogs 0.14**, time-only 0.59) | ≥ 0.40 | PASS (narrow) |
| **S1 val CSR Δ vs LF-1** | **+0.007 [−0.006, +0.020]**; val cmAP −0.005; F1 −0.003; empty false alarms +0.010 | CSR ≥ +0.02, CI > 0 | **STOP; test never run** |

**Reported at S1:**
- Time-only CSR **+0.030 [0.000, +0.048]**. This is the only signal, and it's borderline.
- On top of the refit it adds nothing: +0.004 [−0.010, +0.020].
- Crops hit the call 95% of the time on val.
- **But the crop raised absent candidates more than present ones:** mean gain +0.157 vs +0.107. Mammal val AP fell from 0.730 to 0.693.

---

## 7. What we have learned

1. **Frozen Perch on the full 5 s window already uses what fixed splits, band filters, MixIT separation and species-guessed crops offer.** None improved the ranking of co-present species (docs 27, 28).
2. **The one reliable gain comes from re-weighting the scores we already have.** The refit control raised CSR by +0.053 on test and +0.120 on val. It hasn't been adopted yet; it needs its own pre-registered test.
3. **Knowing where the call is would help a lot.** True time + pitch boxes gave +0.45 on time-only overlap (doc 23). Guessing where it is fails, because the crop also raises absent species (doc 28).
4. **So the missing piece is a component that has *learned* whether a call is present: a trained call detector.** It is trained with examples of no call, so it doesn't invent boxes for absent species.

---

## 8. Proposed methodology going forward

### 8.1 Architecture

```
5 s clip ─┬─► Perch (frozen), full clip ─────────────► full-clip scores A (all species)
          │                                                   │
          └─► call detector (trained) ─► boxes + confidence   │
                    │                                         │
                    └─► crop each box (time + pitch, V5) ─► classify each box ─► one species B1, B2, ...
                                                                  │
                     aggregation model (per-species weights) ◄────┘  inputs: A, B, box confidence
                                  │
                                  ▼
                        final multi-species output
```

- **Left branch:** the current system, unchanged. Nothing it catches is lost.
- **Right branch:** finds each call as a time-and-pitch box. Each box holds one call, so a single label per box is correct.
- **Box confidence goes to the aggregator,** so a weak box cannot create a false alarm (the failure in doc 28).
- **The aggregator** is the same per-species, non-negative, taxon-pulled weight form as doc 27's Track B.

### 8.2 Components

**Call detector.**
- **Recommended form:** a small CNN predicting a **time × pitch-band activity map**. Neighbouring active cells are grouped into boxes.
- **Why this form:**
  - it handles very short calls (a quarter of train boxes are under 0.13 s);
  - it can learn timing only from frog boxes without a tight pitch range (only 40% of frog boxes have one, vs 82% of bird boxes).
- **Alternatives considered:** an object detector (YOLO / Faster R-CNN) struggles with dense tiny frog notes. A head on Perch's 16 × 4 internal map is too coarse (about 0.3 s × a quarter of the pitch range per cell).
- **Training data:** 26,018 call-level train boxes from 1,210 recordings (`data/derived/call_level/`, outer bout boxes removed).
- **Labels are target-species only,** so unlabelled areas are treated as **unknown, not "no call"**, using positive-unlabelled training. Otherwise the detector learns to ignore exactly the non-target calls we want.

**Box classifier.**
- Perch on the V5-style crop.
- Optionally a head trained on Perch features of train-box crops, which also covers frogs.
- BirdNET is optional, as a source of model diversity. It is mostly birds and expects 48 kHz / 3 s input.

**Aggregator.** For each species j: `s_j = a·A_j + c·H_j + d·max over boxes named j of (box confidence × box score) + b`. Fitted on train with out-of-fold inputs, pulled toward taxon weights. Val picks λ.

### 8.3 Stages, each with a stop rule (pass marks to be frozen in a pre-registration doc before any run)

| Stage | Question | Data | Proposed measure and mark |
|---|---|---|---|
| **R** (independent, can run first) | Is the refit itself a real improvement? | full train, val picks λ | Test cmAP not down; CSR ≥ +0.02 with CI > 0; F1 and empty-window rate after recalibration not worse than 0.01 / 0.02 |
| **D1** | Does the detector find calls at all? | val | Call-level recall at a fixed proposals-per-window budget; IoU ≥ 0.3 in time |
| **D2** | **Does it find the quiet call in overlap?** (make-or-break) | val | Call-level recall on `time_only` within 0.10 of `none`. Otherwise STOP |
| **D3** | Do detected boxes name species like true boxes? | val | Doc 23's G2 with detected boxes: ≥ +0.10 vs window, CI > 0. Report the share of the oracle (V5) gain kept |
| **D4** | Does the full system beat the refit? | val gate, then test once | **vs the refit control R** (not just LF-1): CSR ≥ +0.02 with CI > 0, time-only slice recall up, cmAP not down > 0.01, empty-window false alarms not up > 0.02 |

**Baselines the final system must be compared against:**
1. LF-1 (current system).
2. The refit control (SE-NONE / stage R).
3. The oracle ceiling: true boxes (doc 23 V5).

**Targets to beat:**
- time-only recall **0.298** (test) / 0.147 (test_region);
- CSR **0.354** (LF-1) / **0.407** (refit).

### 8.4 Risks and limits (known before starting)

| Risk | Effect | Mitigation |
|---|---|---|
| Labels are target-species only | The detector learns to skip unlabelled calls; precision can't be measured | Positive-unlabelled training; judge by recall; a small fully labelled check set would help a lot |
| Faint calls in overlap | The detector faces the same masking as Perch | D2 tests this directly and stops the work if it fails |
| Same time *and* same pitch | Boxes overlap; the crop holds both calls | Expect little gain; report separately; the `time_freq` tag is inflated by squirrels |
| Calls < 0.5 s | Naming from crops is worse (doc 23) | Report by call length; keep the full-clip branch |
| Frogs | Loose pitch labels; few species profiled | Train frog boxes on timing only; report by taxon |
| Small overlap test sets (83 / 16 time-only windows) | Wide CIs | Pool test sets for CSR; bootstrap over recordings; state limits plainly |
| Same-species overlap | Cannot be evaluated on our test sets | Out of scope unless an evaluation set is labelled |

### 8.5 Order of work

1. **Stage R** (refit, about 1 day). It is independent and the best-supported gain.
2. **Pre-register D1–D4.**
3. **Data prep:** call-level targets and unknown regions.
4. **Train the detector, then D1 and D2.** Stop here if D2 fails.
5. **D3, then D4.**

---

## Appendix: sources

| Benchmark | File |
|---|---|
| System metrics, overlap slice recall | `results/calibration_lf1/metrics.json`, `run.log` |
| Taxon / family / species tables | `results/breakdown_lf1/tables.md` |
| Same-species overlap | doc 15 §4; `results/breakdown_lf1/tables.md` |
| Crop naming (G1/G2) | `results/crop_naming/`, `results/crop_naming_val/`; doc 23 |
| Splitting pilots, CSR baselines | `results/splitting/eval/metrics.json`; doc 27 |
| Species-conditioned crops | `results/species_views/` (`l0.json`, `s0.json`, `eval/s1.json`, `l0_crops.png`); doc 28 |
| Call-level boxes | `data/derived/call_level/boxes_call_level.csv` |
| Code | `src/b37` (crops), `b41–b43` (splits, MixIT), `b44–b45` (species views) |
