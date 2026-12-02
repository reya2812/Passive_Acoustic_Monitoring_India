# 43 — Everything since the last meeting (2026-11-26 → 2026-11-27)

This is one place for all the work since the supervisor meeting on the seven points: what was asked, what was built, every result, and the bug found along the way.

Every experiment had its decision rule written **before** the result (plan docs 31, 33, 35, 36, 40, 42). Results docs: 32, 34, 37, 38, 41.

Kept fixed throughout:
- splits (train / val / test / test_region = Jharkhand, seed 1404);
- the Perch 2.0 ONNX model;
- the stored audio;
- val/test were never augmented;
- nothing was pushed to the team repo.

Heavy runs were on the Plaksha HPC (RTX PRO 6000 MIG slices).

---

## 1. What the professor asked for at the meeting

1. **Keep the whole-clip Perch branch** for context.
2. Add a **call detector** that finds *where* calls are on the spectrogram (class-agnostic, not *which* species), then run Perch on each detected call.
3. **Combine the branches with learned weights** (not hand-set).
4. Masking idea: keep the full 5 s timeline and replace other sounds with **silence, not noise**.
5. Try **group-specific models** (bird / frog / mammal, e.g. BirdNET) next to Perch, fused with learned weights.
6. Consider a richer head (**transformer** instead of MLP).
7. Bring results. In particular, the 39% → 84% crop result came from **human** boxes, so an automatic detector has to reproduce it.

## 2. The architecture that was built

```
5 s clip ──► Perch (whole clip) ─────────────────────────────┐
         ├─► Head A (on the whole-clip Perch embedding) ─────┤
         ├─► call detector (WHERE only) ─► each call ─► Perch ┼──► learned per-species weights ──► species scores
         └─► BirdNET (bird specialist, whole clip) ──────────┘     (≥ 0, shrunk to taxon-group weights)
```

- **Per-call input (V5)**:
  - 5 s centred on the call;
  - outside the call (± 0.25 s) turned down 20 dB;
  - optionally band-passed to the call's pitch range.
- **Combination**, per species:
  - `s = a·P + c·H + d·Bmax + e·Bmean (+ f·BirdNET) + b`, where Bmax / Bmean = max / mean of the per-call Perch scores in the window;
  - weights ≥ 0, balanced BCE, shrunk to the taxon group's weights with strength λ;
  - fitted on half the train recordings (`train_fit`), λ picked on val;
  - windows with no call fall back to the whole-clip score.
- **Measured against two systems**:
  - **LF-1**, the current system (test cmAP 0.583);
  - **NONE**, the *same refit without the new branch* (test 0.588). Refitting alone can add gains (doc 27), so NONE is the honest control.
- **Measures**:
  - macro AP (cmAP) on test and on Jharkhand (new region);
  - **CSR** = recall on windows with ≥ 2 labelled species (the overlap problem);
  - 95% CIs by bootstrap over recordings.

---

## 3. Step 1 — Does the design work with perfect (human) boxes? (docs 31, 32)

**Question:** if the detector were perfect, would the per-call branch help? The human boxes stand in for the detector.

**Two masking versions tested:**
- **SIL (the professor's)**: same 5 s timeline, everything outside the call set to silence.
- **V5**: re-centred, the rest turned down 20 dB.

**Result: GO** (rule: test ≥ +0.02 with CI > 0, Jharkhand ≥ −0.01).

| System | test cmAP | Birds | Frogs | Mammals | Jharkhand | CSR vs NONE |
|---|---|---|---|---|---|---|
| LF-1 | 0.583 | — | — | — | 0.422 | — |
| NONE | 0.588 | 0.632 | 0.495 | 0.317 | 0.426 | — |
| **V5** | **0.635** | 0.678 | 0.490 | 0.439 | 0.427 | +0.005 |
| SIL | 0.574 | 0.617 | 0.485 | 0.306 | 0.385 | −0.054 |

- V5 minus NONE: **+0.047 [+0.028, +0.069]**.
- Within windows that all have boxes: +0.069, so the gain comes from better naming, not from "a box gives away the answer".
- **Silence on the same timeline hurt**: Jharkhand −0.041, CSR −0.054. This is the professor's suggestion, tested.
- No gain on co-occurring species (CSR +0.005), and none for frogs.

> ⚠ **Correction:** the original run (the table above) was missing V5 scores for 27% of windows (a GPU memory crash, see §9). **Re-run with full coverage (job 17773): still GO, with a larger gain.**
>
> | Corrected (minus NONE) | test cmAP | Diff | Jharkhand | CSR |
> |---|---|---|---|---|
> | **V5 human boxes (with pitch limits)** | **0.645** | **+0.057 [+0.035, +0.082]** | +0.003 | −0.006 |
> | SIL (silence) | 0.574 | −0.014 [−0.025, +0.001] | **−0.029** [−0.051, −0.015] | **−0.054** |
>
> SIL still hurts.

---

## 4. Step 2 — Detector v1 (docs 33, 34)

- **What:** YOLO11s on spectrogram images (640 × 320). Trained on the half of train **not** used to fit the fusion weights, so step 3 stays honest. Bird boxes only, one class "call".
- **Gate (val recall @ IoU 0.3 ≥ 0.50): PROCEED, but only just.**

| Bird boxes | Val | Test | Jharkhand |
|---|---|---|---|
| Recall @ IoU 0.3 | 0.52 | **0.19** | 0.25 |
| Time-only recall @ 0.3 | 0.64 | 0.37 | 0.32 |
| Recording-mean recall @ 0.3 | 0.45 | 0.34 | 0.29 |

**Why val looks better than test:**
- One set of Uttarakhand val recordings (847 of 2,451 boxes) has recall 0.93.
- Short calls (≤ 0.1 s) are almost never found.
- High-pitched calls are found in val but not test.

**Bug fixed before reading results:** the confidence-threshold pick had silently seen no val boxes.

## 5. Detector v2 (docs 35, 37)

**Changes from v1:**
- finer time resolution (5 ms hop, 1024 × 512 images);
- per-row median noise removal;
- **v2a** trained on the same half as v1; **v2b** trained on all of train;
- gate on **recording-mean** recall, so one site can't dominate.

| | v1 | v2a | **v2b** |
|---|---|---|---|
| Val recording-mean recall (gate) | 0.45 | 0.49 (WEAK) | **0.57 (PROCEED)** |
| Test recording-mean recall | 0.34 | 0.26 | 0.24 |
| Test pooled recall | 0.19 | 0.22 | 0.27 |
| Test time-only recall | 0.37 | 0.41 | 0.53 |
| Jharkhand recording-mean recall | 0.29 | 0.45 | **0.51** |
| Test recall, calls < 0.3 s | — | 0.10 | 0.04 |

- **The new region improved a lot**: Jharkhand 0.29 → 0.51.
- **Test per recording did not improve**, and short calls are still missed.
- The val→test gap (0.57 vs 0.24) means the detector still learns recording-specific patterns.

## 6. Step 3 — The full architecture with the automatic detector (docs 36, 38)

**Setup:**
- v2a boxes on `train_fit` (it never saw those recordings); v2b boxes on val / test / Jharkhand.
- Top 10 per window, V5 views.
- **Coverage verified complete.**

**Detector branch: NOT YET.**

| System | val | test | Jharkhand |
|---|---|---|---|
| LF-1 | 0.524 | 0.583 | 0.422 |
| NONE | 0.533 | 0.588 | 0.426 |
| + detector boxes | 0.548 | 0.583 | 0.415 |

- Minus NONE: test **−0.005 [−0.017, +0.007]**; Jharkhand −0.011; CSR +0.003.
- The val gain didn't carry to test. About **0%** of the human-box gain survived, so **the detector is the bottleneck**.

**BirdNET bird branch: KEEP.**
- Setup: BirdNET v2.4 on the whole clip, 269 of our bird species mapped by scientific name, added as a learned-weight feature.
- Rule: test birds ≥ +0.01 with CI > 0, and Jharkhand ≥ −0.01.

| V5 + BirdNET minus V5 | Diff | 95% CI |
|---|---|---|
| test birds | **+0.030** | [+0.007, +0.038] |
| test all | +0.025 | [+0.004, +0.031] |
| Jharkhand | **+0.036** | [+0.016, +0.060] |

**All candidates in that run:**

| System | test | Jharkhand | test birds | CSR vs NONE |
|---|---|---|---|---|
| NONE | 0.588 | 0.426 | 0.632 | — |
| + BirdNET only | 0.595 | 0.468 | 0.640 | **−0.057** |
| + detector only | 0.583 | 0.415 | 0.625 | +0.003 |
| **+ detector + BirdNET** | **0.607** | **0.451** | **0.656** | +0.015 |

- Full system vs LF-1: **+0.024 [+0.003, +0.032]**.
- Full system vs NONE: +0.019 [−0.001, +0.029], missing the pre-set bar by a hair.
- ⚠ The combination is **more than the sum of its parts**: detector −0.005, BirdNET +0.007, together +0.019. This is unexplained (see §8), so this number is not trusted as a claim yet.
- Licence note: BirdNET weights are CC BY-NC-SA (non-commercial). This is fine for academic work.

## 7. Two quick checks (docs 40, 41)

**Check A — do calls need their pitch range, or only their timing?** Human boxes with no band-pass (timing only). **Coverage complete.**

| Minus NONE | Diff | 95% CI |
|---|---|---|
| test | **+0.063** | [+0.038, +0.082] |
| Jharkhand | **+0.043** | [+0.015, +0.061] |
| CSR | −0.004 | [−0.022, +0.016] |

- Test cmAP 0.651.
- By taxon: birds 0.705, frogs 0.491, mammals 0.354.
- **Decision: TIME IS ENOUGH.** A detector only needs to find *when* calls happen.
- **Pitch limits vs timing only, both runs complete**:
  - test: 0.645 with pitch limits vs 0.651 timing only, about equal;
  - Jharkhand: +0.003 vs **+0.043**, so timing only is clearly better in the new region.
  - So pitch limits don't help, and hurt on the new region. Mammals are the exception (0.439 with pitch vs 0.354 without).

**Check B — a fixed grid instead of a detector** (9 time slots × 3 pitch bands = 27 tiles).
- Grid alone: test +0.007 [−0.010, +0.022], CSR **−0.068**. Decision: **NOT YET**.
- Grid + BirdNET: test 0.632 (reported only). Super-additive again, so not trusted.
- ⚠ The original run was missing 7% of windows. **Corrected (full coverage):**
  - grid alone test +0.001 [−0.016, +0.023], CSR −0.063, so still **NOT YET**;
  - grid + BirdNET test 0.618, vs NONE +0.031 [+0.007, +0.049], Jharkhand +0.043, CSR −0.052;
  - vs doc 38's detector + BirdNET (0.607): +0.011 [−0.003, +0.028], not a clear difference;
  - super-additivity is still there: grid +0.001, BirdNET +0.007, together +0.031.

## 8. Open problem — the "super-additive" branch + BirdNET effect

In both doc 38 and doc 41, adding BirdNET on top of a per-call branch gave much more than either alone. Possible causes to check before any combined number is claimed:
- λ is picked separately per candidate;
- for non-bird species the BirdNET feature duplicates P;
- an interaction in how the non-negative weights are fitted.

**Not investigated yet.**

## 9. Bug found today — silent scoring crashes (and what was fixed)

**What happened:**
- Scoring runs 8–16 Perch processes on one GPU slice. On a smaller slice some ran **out of GPU memory and crashed**.
- The job did not stop. The fit ran on incomplete scores, and the missing windows fell back to whole-clip Perch, which quietly shrinks any gain.

**Audit of every run:**

| Run | Windows missing |
|---|---|
| Step 1 human boxes, V5 (doc 32) | **5,935 / 21,635 (27%; 397 test)** |
| Step 1 human boxes, SIL (doc 32) | 1,006 (train only) |
| Grid (doc 41) | 2,024 (7%) |
| Stage 1 YOLO timing-only (doc 42) | 8,559 (38%), so that result (−0.011) was discarded |
| Step 3 detector (doc 38) | 0 |
| Check A timing-only (doc 41) | 0 |

**Fixes:**
- the scorer retries in smaller batches, then on CPU, instead of crashing;
- a coverage audit (`src/b61_audit_scores.py`) now runs inside every job, and the job stops if anything is missing;
- docs 32 and 41 carry a correction note.

**Re-runs:** job 17773 refit doc 32, the grid and stage 1 with full coverage (done; results in §3, §7, §10). The conclusions didn't flip: step 1 is still GO (+0.057), and the grid is still NOT YET.

## 10. In progress — the time-only call detector (doc 42)

**Stage 1 — today's YOLO boxes with pitch removed (full coverage): NOT YET.**
- Test 0.590, vs NONE +0.002 [−0.018, +0.017]; Jharkhand −0.001; CSR 0.000.
- Better than with pitch (−0.005), but still about 0. Using the YOLO detector for timing only isn't enough, because it misses too many calls on test.

**Stage 2 result: detector gate PROCEED (val 0.56), but the full system is NOT YET** (doc 45).
- Test recall per recording: 0.28. Short calls 0.32 (YOLO: 0.04). Frogs are now found (0.34).
- Full system test +0.003 [−0.018, +0.018] vs NONE; Jharkhand −0.003. About 4% of the human-timing gain is kept.

**Stage 2 design:** a new 1-D detector:
- 64-band log-mel with per-band noise removal;
- a CRNN that says "call / no call" every 10 ms;
- trained on **all call types** (birds, frogs, mammals), still class-agnostic;
- **Ta** trained on the detector half of train (for honest `train_fit` intervals), **Tb** on all of train;
- threshold picked on val; gate = val recording-mean time recall ≥ 0.50;
- then the full system is run with its intervals (job chain 17769 → 17770 → 17774).

**Ceiling to compare against:** human timing, +0.063.

**Results:** see above and doc 45.

---

## 10b. Two ideas from a new preprint (Hopping et al., bioRxiv 2026-10-19) — doc 44

The paper uses **Amazon data, not ours**, and **counts** species rather than naming them, so it does not solve our task. Two of its ideas bear on our unsolved overlap problem.

**Test 1 — does Perch push one species down when another sings at the same time?**
- The paper blames Perch 2.0's softmax output.
- Test: 1,500 controlled mixes from train recordings. Each single-species bird clip is mixed with a different bird, or with an empty clip.
- Measure: the drop in the first bird's score beyond the drop from added sound, in SDs.

| | Penalty | 95% CI |
|---|---|---|
| Perch 2.0 | −0.22 | [−0.26, −0.18] |
| BirdNET (sigmoid, no softmax) | **−0.32** | [−0.38, −0.27] |
| Perch minus BirdNET | +0.10 | [+0.07, +0.14] |

**Decision: PERCH PENALISED, NOT SPECIFIC.** A second bird does mask the first, but BirdNET suffers *more*, so the softmax explanation does not hold on our data. Masking is a general problem of whole-clip classifiers, so isolating or separating calls remains the right direction.

**Test 2 — MixIT separation branch with the paper's noise-channel filter, in the learned-weights fit: NOT YET** (doc 46).

| Branch | Test diff vs NONE | CSR vs NONE |
|---|---|---|
| Filtered | +0.001 [−0.004, +0.007] | −0.003 |
| Unfiltered | −0.008 | **−0.060** |

- The filter removes the damage that separation does to CSR, but the branch adds nothing; the learned weights switch it off (bird weight 0.04).
- Channels: 53% active, 32% silent, 14% tonal insect.

## 11. Where each meeting point stands

| Point | Status | Evidence |
|---|---|---|
| Keep whole-clip branch | Done | Always a branch; it keeps a large learned weight |
| Detector finds WHERE only | Done | YOLO v1/v2 (boxes), now a time-only detector |
| Learned weights | Done | Per species, ≥ 0, shrunk to group weights |
| Silence on same timeline | **Tested, hurt** | Jharkhand −0.041, CSR −0.054 (doc 32) |
| Group-specific models | Birds done (BirdNET **KEEP**); frogs/mammals not done | No off-the-shelf frog/mammal model found yet |
| Transformer head | Not started | Needs its own plan |
| Reproduce human-box gain automatically | **Not yet** | Human timing +0.063; YOLO −0.005; YOLO timing only +0.002; 1-D time detector +0.003 |

## 12. Main conclusions so far

1. **The design works when the calls are found.** Human call timing alone gives test 0.651 vs 0.588 (+0.063), and Jharkhand +0.043. Human boxes with pitch give 0.645 (+0.057), but Jharkhand only +0.003.
2. **Finding the calls on unseen recordings is the bottleneck.** The YOLO detector reaches 0.57 on val but 0.24 on test (per recording), and keeps ~0% of the gain.
3. **Timing is enough.** The detector doesn't need pitch. That makes the problem easier and is where the work is now.
4. **BirdNET helps birds** (+0.030 test, +0.036 Jharkhand) and is kept. The combined numbers need the super-additivity explained first.
5. **No method so far fixes co-occurring species** (CSR stays about 0, or drops with BirdNET or the grid). The controlled mixing test shows a second bird masks the first in both Perch and BirdNET; it is not a Perch softmax quirk.
6. A silent scoring bug was found and fixed. Affected results are being re-run, and every job now checks completeness.

## 13. Next steps

**Most informative next diagnostic: a degraded-oracle curve.**
- Take the human timing boxes, keep 70 / 50 / 30% of them, and add false intervals at matching rates.
- This shows how much detector recall and precision the branch needs, and whether misses or false alarms cost more.
- Proposed in doc 45.

Earlier list:

1. Finish the time-only detector and its full-system run (in progress).
2. Read the corrected step 1 / grid numbers, and settle whether pitch limits help or hurt.
3. Explain the branch + BirdNET super-additivity (same λ for all candidates; BirdNET only on bird species).
4. Short calls: the main detector weakness.
5. Frog / mammal specialists; the transformer head (each with its own plan).
6. Overlap (CSR) remains unsolved; it needs a dedicated idea.

## Files

| Doc | Content |
|---|---|
| 31 / 32 | Step 1 plan / results |
| 33 / 34 | Detector v1 plan / results |
| 35 / 37 | Detector v2 plan / results |
| 36 / 38 | Step 3 + BirdNET plan / results |
| 39 | Overnight summary |
| 40 / 41 | Quick checks plan / results |
| 42 | Time-only detector plan |

- Code: `src/b46`–`b61`, `src/hpc_*.sh`.
- Results: `results/oracle_boxes/`, `results/detector*/`, `results/step3/`, `results/quick_checks/`, `results/time_detector/`.

---

## 12. After meeting 2 (27–28 Nov): see docs 48, 49 and 50

All meeting-2 items were run overnight. Full results are in doc 49, the deck explainer is doc 50, and the deck is `PAM_India_Final_Journey.html`.

| Item | Result |
|---|---|
| WP1 full table | On Perch's 341 species, Perch scores 0.581 and LF-1 0.609. At the same calibration, LF-1 recall is 0.49 vs 0.31 and F1 is 0.61 vs 0.44, at the same precision. |
| WP2 | With human timing, learned weights are needed (+0.028). With detector boxes, a simple average is enough. Extra call slots add nothing. |
| WP3 | Detector + BirdNET super-additivity is NOT ESTABLISHED: at a fixed λ it equals BirdNET alone. BirdNET's own gain is real (the shuffled control loses it). |
| WP5 | PANNs zero-shot detector: STOP (val recall 0.22). |
| WP6 | No frog model exists. PANNs as a mammal specialist is a borderline KEEP on top of BirdNET, driven by dogs. |
| WP7 | Detector needs about 50% call recall on new recordings. Ours reach about 28%. |
| WP4 | RT-DETR: see doc 49. |
