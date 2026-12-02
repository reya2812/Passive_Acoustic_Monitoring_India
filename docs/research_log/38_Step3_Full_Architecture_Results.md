# 38 — Step 3: full architecture with the automatic detector, plus the BirdNET bird branch (results)

Run 2026-11-27, 05:50–06:25 IST, Plaksha HPC.
- Step 3: job 17675.
- BirdNET evaluation: job 17676.
- Comparisons: jobs 17678 and 17679.

Rules are from doc 36, written before these numbers.

Files:
- `results/step3/hpc/v2/eval/` (step 3)
- `results/step3/hpc/v2/eval_bn/` (with BirdNET; includes the two `compare_*.json`)

## Setup (as doc 36)

- Boxes on `train_fit` come from detector **v2a** (conf 0.075): 39,501 boxes in 14,972 windows. v2a never saw these recordings.
- Boxes on val, test and test_region come from **v2b** (conf 0.05): 17,110 boxes in 7,588 windows.
- At most 10 boxes per window.
- Share of windows with ≥ 1 detected box: train subset 79%, val 67%, test 62%, Jharkhand 73%.
- Per-call input: V5. Per species, `s = a·P + c·H + d·Bmax + e·Bmean + b` with weights ≥ 0, shrunk to taxon weights, λ picked on val.

## 1. Detector branch: decision **NOT YET**

| System (λ picked on val) | val cmAP | test cmAP | Jharkhand cmAP |
|---|---|---|---|
| LF-1 (current system) | 0.524 | 0.583 | 0.422 |
| NONE (same refit, no new branch) | 0.533 | 0.588 | 0.426 |
| + detector-box branch (V5) | 0.548 | 0.583 | 0.415 |

Detector branch minus NONE:

| | Diff | 95% CI |
|---|---|---|
| test cmAP | **−0.005** | [−0.017, +0.007] |
| Jharkhand cmAP | −0.011 | [−0.038, +0.011] |
| co-occurring-species recall (CSR) | +0.003 | [−0.011, +0.022] |

- The gain on val (+0.015) **did not carry to test**. No gain has a CI lower bound > 0, so by doc 36 the outcome is **NOT YET**: the detector is the bottleneck.
- Share of the perfect-box gain kept: about **0%** of doc 32's +0.047.
- Within test windows where the detector placed boxes: −0.008 [−0.022, +0.013] vs LF-1. The boxes that are found do not add information on test.
- The learned weights still give the box branch real weight (bird median: P 0.61, box-max 0.26). It fits on train / val but does not generalise. This matches doc 37: detector recall per recording on test is 0.24, against 0.57 on val.

**Meaning:** the architecture's ceiling is real (doc 32: +0.047 with human boxes). Today's detector does not find enough of the test calls, especially short ones (< 0.3 s, 4% found), to reach it.

## 2. BirdNET bird-specialist branch: decision **KEEP**

The professor suggested group-specific models next to Perch.
- BirdNET v2.4 runs on the whole clip (three 3 s segments, max taken).
- It covers the 269 vocab bird species that match BirdNET's labels by scientific name.
- It is added as one more learned-weight feature.

Doc 36 rule: compare with vs without BirdNET (the system without it is the detector-box system V5). Keep it if test birds cmAP ≥ +0.01 with CI lower bound > 0, and Jharkhand ≥ −0.01.

| V5 + BirdNET minus V5 | Diff | 95% CI |
|---|---|---|
| test, birds (68 species) | **+0.030** | [+0.007, +0.038] |
| test, all species | +0.025 | [+0.004, +0.031] |
| Jharkhand, birds / all | **+0.036** | [+0.016, +0.060] |

Both conditions are met: **KEEP**.

All candidates (from the BirdNET b47 run; val picked V5 + BirdNET):

| System | val | test | Jharkhand | test birds | vs LF-1 test | vs NONE test | vs NONE Jharkhand | CSR vs NONE |
|---|---|---|---|---|---|---|---|---|
| NONE | 0.533 | 0.588 | 0.426 | 0.632 | +0.005 [−0.004, 0.012] | — | — | — |
| + BirdNET only | 0.559 | 0.595 | 0.468 | 0.640 | +0.012 [−0.008, 0.023] | +0.007 [−0.011, 0.017] | +0.041 [0.004, 0.064] | **−0.057** [−0.086, −0.025] |
| + detector boxes only | 0.548 | 0.583 | 0.415 | 0.625 | −0.000 [−0.012, 0.011] | −0.005 [−0.017, 0.007] | −0.011 | +0.003 |
| **+ detector boxes + BirdNET (val pick)** | **0.565** | **0.607** | **0.451** | **0.656** | **+0.024 [0.003, 0.032]** | +0.019 [−0.001, 0.029] | +0.025 [−0.008, 0.058] | +0.015 [−0.002, 0.039] |

### Reading

- **The full system (whole-clip Perch + head + detector boxes + BirdNET, learned weights) is the best automatic system so far.** Test cmAP is 0.607 vs LF-1's 0.583: +0.024, CI [+0.003, +0.032].
- Measured against the stricter NONE control, it is +0.019 with a CI lower bound of −0.001. That misses doc 36's ADOPT bar by a hair. Report it as promising, not established.
- **BirdNET alone helps Jharkhand a lot** (+0.041) but hurts co-occurring species (CSR −0.057): it tends to name one dominant bird.
- **With the detector boxes, CSR recovers** (+0.015) and test improves more than either branch alone. This looks like a real interaction (boxes help separate overlapping calls; BirdNET helps naming), but this combined comparison was not pre-registered as its own test. Treat it as a hypothesis.
- Frogs and mammals are unchanged (BirdNET covers birds only).

## Caveats

- **BirdNET's own training data** (Xeno-canto / Macaulay) is unlikely to contain our recordings, which are PAM deployments in India. This was not checked.
- **BirdNET licence**: the model weights are CC BY-NC-SA 4.0 (non-commercial). This is fine for academic research; check before any other use.
- Several systems were compared on test. Only the pre-registered comparisons above carry a decision.

## What this means for the plan

1. The architecture is sound (doc 32 ceiling). **The detector is the bottleneck** on unseen recordings.
   Next options: train on more varied recordings; a time-only detector (time recall is higher: 0.53 vs 0.27); specific work on short calls.
2. **Keep the BirdNET bird branch** in the system.
3. Not done: frog and mammal specialists (no off-the-shelf model identified); the transformer head (needs its own plan).
