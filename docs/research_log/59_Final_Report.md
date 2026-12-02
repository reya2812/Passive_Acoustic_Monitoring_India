# 59. PAM India: final report (project overview + everything since meeting 2)

*Written 30 Nov 2026. It covers the whole project briefly (§1–2) and everything since the second supervisor meeting (27 Nov) in full (§3–9). It ends with how to present it (§10). Every number is copied from docs 49–58; the full tables are in doc 60 (results only). Supporting docs and code are in `PAM_India_Final_Package.zip`.*

---

## Contents

1. The project in one page
2. What we did before meeting 2
3. What meeting 2 asked for
4. Round 1: the meeting work packages
5. Rounds 2–3: trying to make a detector work
6. Why the detectors failed (diagnosis)
7. Dropping the detector: grid crops, MixIT, and the new final model
8. Last attempts to improve the final model
9. The final model and what it means
10. How we are presenting it
11. Limitations and future work
12. Method rules, compute and files

---

## 1. The project in one page

**Task.** We listen to Indian field recordings (passive acoustic monitoring, PAM) and name **which of 362 species are calling in each 5-second clip**. The species are birds, frogs, mammals and insects, and several often call at once.

**Data.** The India Ecoacoustics Network (IEN) Type A data:
- 1,703 ten-minute recordings from 22 states/UTs, made by 35 volunteers;
- about 36,400 time–frequency boxes drawn around calls;
- the team's own preprocessing pipeline (32 kHz mono cache, 5 s windows, box tags).

**Splits** (fixed for the whole project, seed 1404):
- train / val / test are split **by contributor**, so no recorder, site or labelling habit leaks;
- **Jharkhand** is a state held out entirely (`test_region`), our test of generalising to a new region;
- evaluation windows: val 7,882, test 2,756, Jharkhand 773.

**Base model.** Google's **Perch 2.0**, a frozen pretrained bird/animal sound model (about 102 M parameters). We never fine-tune it; we build on its outputs and embeddings.

**Main metric.** **cmAP**, the mean over species of average precision. It measures how well each species is ranked across clips. 95% confidence intervals come from a bootstrap over recordings (500 resamples).

We also report detection precision / recall / F1 after one calibration step, Jharkhand cmAP, and CSR (recall on clips with ≥ 2 species, the overlap problem).

**The core problem.** Whole-clip models miss species when calls overlap. Recall is 0.59 on clips without overlap but 0.30 where species overlap in time (doc 29). A second bird masks the first in both Perch and BirdNET.

---

## 2. What we did before meeting 2 (docs 01–47, short)

| Stage | What | Result |
|---|---|---|
| Baselines A/B (doc 08) | A linear head on frozen Perch embeddings, without (A) and with (B) mixing augmentation | Test cmAP A 0.387, B 0.365. Mixing did not help. Perch's own logits beat both heads on the species it knows (0.581). |
| Our system **LF-1** (docs 10–17) | Perch logits + our trained head (**Head A**), combined with learned per-species weights, then calibrated | Ranking about level with Perch (0.609 vs 0.581, 341 species), but at the same precision **recall 0.31 → 0.49, F1 0.44 → 0.61, frogs 0.35 → 0.50**. It finds about 58% more of the species that are present. |
| Failure analysis (docs 15, 29) | Breakdown by overlap, SNR, taxon, region | Overlap is the main failure: recall 0.59 vs 0.30. The region shift is large. |
| Pilots (docs 23–30) | Crop-then-classify, splitting, species-conditioned views, FFT features | Classifying human-boxed crops lifted recall on overlapping clips sharply (39% → 84%). That motivated the call branch. |
| Meeting 1 → two-branch design (docs 31–47) | Keep whole-clip Perch, add a **call branch** (find each call → Perch on a 5 s view centred on it), combine with learned weights. BirdNET added as a bird specialist. | With **human** call timing the call branch adds **+0.063 to +0.073** cmAP, the biggest gain in the project. Automatic detectors (YOLO, CRNN, PANNs) gave about 0. |

**The architecture** (unchanged since meeting 1):

```
5 s clip ──► Perch (whole clip) ──────────────────────────────┐
         ├─► Head A (our classifier on the Perch embedding) ───┤
         ├─► call branch: WHERE are calls? ─► Perch on each ───┼─► learned per-species weights ─► species scores
         └─► BirdNET (bird specialist, whole clip) ────────────┘    (≥ 0, shrunk to taxon-group weights; λ on val)
```

- Per-call scores are pooled per clip as the **max and mean over calls**. That handles any number of calls.
- Clips with no call fall back to the whole-clip score.

**Names used below:**
- **NONE** = the same learned fit without the call branch. It is the fair control for "does the call branch help?".
- **L1** = two branches (whole clip + calls).
- **L3** = L1 + BirdNET.
- **KEEP rule** = test cmAP − NONE (or − the reference) ≥ +0.01, with the CI lower bound > 0.

---

## 3. What meeting 2 asked for (27 Nov)

The supervisor rated the work 7–8/10 and asked for:

| # | Ask | Where it ended up |
|---|---|---|
| 1 | One table showing the whole journey (Perch → fusion → call branch → ensembles → BirdNET → human best case) | Done (WP1, doc 49) |
| 2 | Aggregate at the logit level; simple vs learned ensemble; handle a variable number of calls | Done (WP2) |
| 3 | Explain *why* detector + BirdNET beat both alone, before claiming it | Done: **the claim does not hold** (WP3) |
| 4 | Try DETR for call detection | Done: RT-DETR, two runs, weak (WP4, doc 53) |
| 5 | Detection models built for environmental sound | PANNs: STOP. BirdNET as a detector: best single detector on test, still no system gain. |
| 6 | Specialist models for frogs and mammals | No frog model exists. Mammal expert: borderline, from dogs. |
| 7 | Keep a strong fallback in case the detector never works | LF-1 + BirdNET |
| 8 | A final presentation of the whole journey | Deck built (`PAM_India_Final_Journey`). It needs updating to this report. |

After that we ran **six more rounds** (docs 52–58) aimed at the one gap: getting the call branch's gain without human timing.

---

## 4. Round 1: the meeting work packages (night of 27–28 Nov, doc 49)

**The journey table (test, 341 Perch species):**

| System | cmAP | Jharkhand | P / R / F1 |
|---|---|---|---|
| Perch alone | 0.581 | 0.418 | 0.78 / 0.31 / 0.44 |
| **LF-1** | 0.609 | 0.422 | 0.79 / 0.49 / 0.61 |
| LF-1 + BirdNET (fallback) | 0.621 | **0.467** | 0.78 / 0.53 / 0.63 |
| Human timing, two branches (L1) | **0.682** | 0.469 | 0.80 / 0.59 / **0.68** |

**What each work package found:**
- **WP2:** with human timing, learned weights beat the best simple average (+0.028 [+0.010, +0.056]). With detector timing, a simple average is enough. Extra "call slots" (2nd/3rd call, call count) add nothing; max/mean pooling is enough.
- **WP3:** the earlier "detector + BirdNET is more than the sum" came from λ selection. At a fixed λ it disappears. BirdNET's own gain is real: shuffling its species columns removes it.
- **WP5:** PANNs as a zero-shot detector: STOP (val recall 0.22; misses short calls).
- **WP6:** no pretrained frog model covers ≥ 3 of our species. PANNs as a mammal expert: mammals +0.041, almost all from dogs (AP 0.22 → 0.47).
- **WP7, how good must a detector be?** Removing human calls at random: gain at 100% kept +0.063, 70% +0.052, **50% +0.027**, 30% +0.013 (n.s.). False alarms cost little. **Target: find ≥ 50% of calls on new recordings.**

---

## 5. Rounds 2–3: trying to make a detector work (28–29 Nov, docs 52–55)

Our first detectors found about 56% of calls on val but only about 28% on test, so they didn't carry over to new recordings. We tried six ways to fix that:

| Detector | Test recall | Full system vs NONE | Decision |
|---|---|---|---|
| **UNION-F1** (YOLO v2 ∪ CRNN, own thresholds; post hoc) | 0.45 | +0.005 [−0.013, +0.022] | NOT KEPT |
| Robust CRNN (background swap, contrast, pitch shift) | 0.31 | +0.007 [−0.009, +0.027] | NOT KEPT |
| BirdNET as a detector (no training) | 0.42 | −0.004 | NOT KEPT |
| Learned combiner of 4 detectors | 0.43 (Jharkhand 0.55) | +0.002 | NOT KEPT |
| RT-DETR run B (meeting ask) | 0.17 | −0.003 | STOP |
| CRNN + Peru external data | 0.44 | +0.005 [−0.015, +0.021] | NOT KEPT |

**The result that mattered:** detector recall went from 0.17 to 0.45, but every full system (L3) landed in the same band: test 0.617–0.626, val 0.595–0.623.

WP7 predicted about +0.02 to +0.03 for 43–45% recall. We got +0.002 to +0.005. So **recall was not what was limiting us**.

At this point the final model was picked on val: **UNION-F1 L3** (val 0.623, test 0.624, Jharkhand 0.481, F1 0.62).

---

## 6. Why the detectors failed (29 Nov, docs 57–58)

We pre-registered tests to find out *why* human timing gives +0.063 and detector timing about 0. All human calls were split into those the detector **found** and those it **missed**, and each set was run through the same fit:

| Call set (test, L1) | Test − NONE |
|---|---|
| All human calls | **+0.063** [+0.038, +0.082] |
| Human calls the CRNN **found** | −0.008 [−0.029, +0.022] |
| Human calls the CRNN **missed** | **+0.046** [+0.018, +0.058] |
| Random human calls, same count as found | +0.013 |

**Findings:**
1. **The calls the detectors find are worth nothing**, even with perfect human boundaries. Almost all the gain is in the calls they miss.
2. **Boundaries and false alarms are not the problem.** The CRNN's median timing error is 10–13 ms.
3. **The found calls are ones Perch already knows.** For UNION-F1, whole-clip Perch's logit for the found call's species has a median of **5.2**, against **1.0** for missed calls. Detectors pick loud, clear calls and choruses. The value is in faint and overlapping calls that whole-clip Perch is unsure about.
4. **Re-selecting among the detector's crops doesn't help** (Amendment 2). Keeping the crops Perch is unsure about, keeping the most confident crops, or keeping a random subset all land at 0.58–0.60. The missing calls are never proposed in the first place.
5. **Human-call ceiling** (Amendment 3): if a detector found exactly the human calls Perch is unsure about, it would beat random calls by +0.015 test and +0.016 val, but no CI cleared zero → NOT SHOWN.

   This is the clearest description we have of what a future detector should find. It is not a result we can claim.

---

## 7. Dropping the detector: grid crops, MixIT, and the new final model (29–30 Nov)

Since the detectors' proposals were the problem, we tested two ways to get per-call views **without any detector**. Both were pre-registered.

### 7.1 Fixed-grid crops (Amendments 4 and 6)

Every clip is cut into **1 s crops every 0.5 s (9 per clip)**. Each crop goes through Perch and feeds the call branch exactly as detector crops did. A 2 s grid (4 crops) was the alternative, and **1 s was picked on val**.

| System (doc 56 species set) | Val | Test | Jharkhand | F1 |
|---|---|---|---|---|
| NONE | 0.569 | 0.602 | 0.426 | |
| L1, UNION-F1 crops | 0.597 | 0.607 | 0.434 | |
| **L1, 1 s grid** | **0.616** | **0.621** | 0.454 | |
| L3, UNION-F1 (old final model) | 0.623 | 0.624 | 0.481 | **0.619** |
| **L3, 1 s grid (new final model)** | **0.637** | 0.637 | 0.472 | 0.596 |

- **Rule:** L1 grid − NONE = **+0.019 [+0.003, +0.036] → KEEP.** It is the first call branch without human timing to pass.
- By the val rule, **the final model changes to L3 with the 1 s grid.**
- **Why it works:** a grid gives a close-up view of *every* part of the clip, including the faint and overlapping calls that the detectors skip.
- **Earlier work:** doc 41 had already tried a grid split by pitch band (27 tiles), with almost no gain (+0.001). Full-band crops are the difference.

### 7.2 Bird MixIT source separation (Amendment 5)

The public Bird MixIT separator (Denton et al. 2022) splits each clip into 4 or 8 sources, and Perch scores each source.
- 8 sources was picked on val: L1 − NONE = **−0.008 [−0.019, +0.003] → NOT KEPT.**
- This repeats doc 46's result. Likely causes: the separator runs at 22.05 kHz, so it loses everything above about 11 kHz; it was trained on other soundscapes; and its sources carry artefacts.
- MixIT on top of the grid gave the best test of all (0.646, Jharkhand 0.484). Its val was 0.0007 below the grid alone, so under our rules it is an observation only.

### 7.3 A correction made along the way

Partway through, one comparison briefly used the wrong species set: the fit scripts' default scores more species than doc 56's comparison does. The conclusion "the grid can't be compared with the final model" was wrong.
- After re-scoring on doc 56's set, the old final model reproduced exactly (0.623 / 0.624 / 0.481), and the comparison above stands.
- The correction is recorded in doc 58.
- Every final-model number in this report uses doc 56's species set.

---

## 8. Last attempts to improve the final model (Amendment 7, 30 Nov)

| Test | Idea | Test vs final model | Decision |
|---|---|---|---|
| 7a | 1 s + 2 s grids together | +0.004 [−0.010, +0.021] | NOT KEPT |
| 7b | A linear call head trained on grid-crop embeddings (labels from overlapping human calls) | +0.008 [−0.002, +0.017] | NOT KEPT |

**What these show:**
- Both raised Jharkhand (7a +0.017, CI above 0) and F1 (7a 0.616), the grid's two weak spots. Neither had higher val or passed the margin, so the final model is unchanged.
- The trained head gave +0.000 at L1. On human crops it had added +0.062 val. 71% of grid crops contain no call, so the head mostly learns "no call".

We stopped here: the 1 s grid looks close to what this setup can reach without placing crops on the right calls.

---

## 9. The final model and what it means

**Final model: two branches + BirdNET with learned weights (L3), where the call branch uses a fixed 1 s grid (no detector).** It was picked by the highest val cmAP, the same rule used for every choice in the project.

| | **Final model (grid L3)** | Previous final (UNION-F1 L3) | LF-1 + BirdNET (fallback) | LF-1 | Perch alone |
|---|---|---|---|---|---|
| Val cmAP | **0.637** | 0.623 | 0.597 | 0.560 | — |
| Test cmAP | **0.637** | 0.624 | 0.609 | 0.597 | 0.581 (341 spp) |
| Jharkhand | 0.472 | **0.481** | 0.467 | 0.422 | 0.418 |
| Calibrated F1 | 0.596 | **0.619** | 0.63 | 0.61 | 0.44 |
| Needs a trained detector? | **No** | Yes (YOLO + CRNN) | No call branch | No | — |

**Against its controls:**
- vs the same system without the call branch: **+0.034 [+0.011, +0.045]** test.
- vs the previous final model: +0.012 [−0.005, +0.028]. **Not significant.**

**Against the benchmark, on the same species (post hoc re-score, 1 Dec, `src/b89_benchmark_rescore.py`, no refitting):** Perch alone only scores the 341 species it knows, so the head-to-head uses those 341 for every system.

| Test, 341 Perch species | Perch alone | Baseline A | LF-1 | **Final model** | Final − Perch [95% CI] |
|---|---|---|---|---|---|
| cmAP | 0.581 | 0.398 | 0.609 | **0.650** | **+0.069 [+0.027, +0.082]** |
| Jharkhand cmAP | 0.418 | 0.289 | 0.422 | **0.472** | **+0.054 [+0.015, +0.086]** |
| Precision (calibrated) | 0.78 | 0.59 | **0.88** | 0.86 | — |
| Recall (calibrated) | 0.31 | 0.41 | 0.49 | **0.57** | — |
| F1 (calibrated) | 0.44 | 0.48 | 0.63 | **0.68** | — |

The final model beats Perch alone significantly on test and on the unseen region. On these species it is also more precise, and it finds about 84% more of the species present (recall 0.31 → 0.57). On the wider Set I (which includes species Perch has no output for) its calibrated F1 is 0.596, slightly below LF-1's 0.607. So the F1 caveat applies only on Set I.

**What it means:**
1. **The architecture works without a detector.** A fixed grid passes the KEEP rule that no detector passed, and it removes the most fragile part of the system. Nothing in it is trained on call boxes, so it does not depend on how well call detection carries over to new sites.
2. **Its advantage over the detector model is small and not significant on test.** It is slightly worse on Jharkhand and F1. The honest claim is "at least as good, and simpler", not "clearly better".
3. **There is still headroom.** Human call timing reaches val 0.650 and test 0.666. That gap is about finding the faint and overlapping calls Perch is unsure about, which no automatic method here could do.

---

## 10. How we are presenting it

**One-sentence story:**
> Whole-clip models miss species when calls overlap. Looking at each call separately fixes a lot of that (+0.063 with human call timing). Trained call detectors couldn't deliver it, because they find the calls Perch already knows. A detector-free 1 s grid does deliver it, and it is our final model.

**Suggested order (for slides later):**
1. **Problem and data:** 362 species, 5 s clips, overlap, contributor splits, Jharkhand as an unseen region.
2. **Perch → LF-1:** same ranking, much better decisions (recall 0.31 → 0.49, F1 0.44 → 0.61).
3. **Why overlap needs per-call views:** recall 0.59 vs 0.30; human-timing call branch +0.063 to +0.073.
4. **Meeting 2 asks, answered:** journey table, simple vs learned, the BirdNET claim withdrawn, DETR, specialists, fallback.
5. **Six detectors, one result:** recall 0.17–0.45, system gain about 0. The "recall isn't enough" chart.
6. **The diagnosis:** found calls worth −0.008, missed calls +0.046; found calls already known to Perch (logit 5.2 vs 1.0).
7. **The fix: no detector.** A 1 s grid passes the rule and becomes the final model (val 0.637).
8. **What didn't work, and why:** novelty selection, MixIT, multi-scale grid, trained head. Each one was pre-registered.
9. **Final model table and honest caveats.**
10. **Future work:** a detector trained to find what Perch is unsure about; more labelled sites; fully labelled test audio.

**Lines to use:**
- "Every decision rule was written down before its result, and the final model was picked on validation, never on test."
- "Our final system needs no call detector. A fixed 1 s grid gets the call branch's gain where six trained detectors could not."
- "On test it is level with our best detector-based model (+0.012, not significant) and simpler to deploy."
- "Human call timing still adds more. The gap is in the faint, overlapping calls Perch is unsure about, and that is the clear target for future work."

**Things to say up front, not wait to be asked:**
- The grid's gain over the old final model is not significant. It is slightly lower on Jharkhand (−0.009) and F1 (0.596 vs 0.619).
- UNION-F1 was a post hoc detector setting.
- One comparison was briefly wrong (species set) and was corrected (§7.3).
- Doc 41 had already tried a pitch-band grid; ours differs by using full-band crops.
- MixIT + grid had the best test (0.646) but was not picked, because picking on test would be cherry-picking.

---

## 11. Limitations and future work

**Limitations:**
- **Labels are incomplete:** volunteers boxed only their target species. "False alarms" may be real calls, so precision is uncertain.
- **35 contributors:** test scores depend on who lands in test, which is why the CIs are wide.
- **Frogs** are split by night: the same sites appear in train and test.
- **Only one split seed.** Several systems are within about 0.005 val of each other, so the val pick between near-ties is partly noise.
- The grid's 9 crops per clip cost about 9× Perch compute in the call branch.

**Future work, in order of expected value:**
1. **A detector trained to find what Perch is unsure about** (faint and overlapping calls), judged by coverage of (clip, species) rather than call recall. Amendment 3 shows the direction is right, though not significantly.
2. **Labelled data from more sites**, to make detection carry over to new recordings.
3. **A fully labelled held-out set** (every call boxed) for honest precision and overlap testing.
4. **Combining the grid with the 2 s grid or MixIT** if Jharkhand matters most. Both helped there, but neither passed the rules.
5. Fine-tuning Perch on crops. This needs GPU time beyond what we had.

---

## 12. Method rules, compute and files

**Rules held throughout:**
- splits, the Perch 2.0 ONNX and the stored audio were never changed;
- val/test were never augmented;
- every rule was written before its result;
- post hoc runs are labelled;
- choices were made on val;
- bootstrap over recordings (500, seed 1404);
- nothing was pushed to the team repo;
- heavy compute ran on the Plaksha HPC (`courses` account; at most 1 GPU job and 2 running jobs).

**Compute since meeting 2:**
- about 30 HPC jobs (doc 56 §7 plus jobs 18234–18409);
- the last six rounds ran CPU-only.

**Files:**

| What | Where |
|---|---|
| This report | `59_Final_Report.md` |
| All results tables | `60_All_Results.md` |
| Plans (rules fixed before results) | docs 48, 52, 54, 57 (with amendments) |
| Results | docs 49, 53, 55, 58; summary up to 29 Nov in doc 56 |
| Previous deck (needs updating to §10) | `PAM_India_Final_Journey.html` / `.pdf`, explainer doc 50 |
| Code since meeting 2 | `src/b64`–`b88`, `src/hpc_p52_*`, `hpc_p54_*`, `hpc_p57*` |
| Raw outputs | HPC `~/pam_india/results/plan48`, `plan52`, `plan54`, `plan57` |
| Package | `PAM_India_Final_Package.zip` (docs + code; no team data) |
