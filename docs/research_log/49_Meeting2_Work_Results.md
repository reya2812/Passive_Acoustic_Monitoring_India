# 49. Results of the work decided in meeting 2 (overnight, 27–28 Nov)

This doc reports the plan in doc 48: WP1, WP2, WP3, WP5, WP6 and WP7 are done, and WP4 (DETR) is still running on the HPC.
All decision rules were fixed in doc 48 before any results came in, and none was changed afterwards.

Raw outputs are in `results/plan48/`:

| Folder | Holds |
|---|---|
| `wp1/table.md` and `table.json` | WP1 / WP2 |
| `wp3_{yolo,grid,crnn}/` | WP3 |
| `wp7/`, `l2.log` | WP7 and the L2 slots test |
| `panns_mammals/` | WP6 |
| `eval_panns/` | WP5 |
| `rtdetr/` | WP4 |

---

## Short version

| WP | Question | Answer |
|---|---|---|
| 1 | The full comparison table, with standalone Perch | Done (below). On Perch's own 341 species, our current system LF-1 ranks at about Perch's level (+0.028, CI just touches 0). At the same calibration it is clearly better at deciding which species are present: F1 0.61 vs 0.44, recall 0.49 vs 0.31, same precision (0.79 vs 0.78). |
| 2 | Simple average or learned weights? | With human call timing, **LEARNABLE NEEDED** (+0.028 [+0.010, +0.056] over the best simple ensemble). With CRNN or YOLO boxes, **SIMPLE IS ENOUGH**. |
| 2 (L2) | Do extra "call slots" (2nd / 3rd call, call count) help? | **SLOTS ADD NOTHING** (human −0.001, CRNN +0.004, both CIs cross 0). Pooling with max and mean is enough. |
| 3 | Why did detector + BirdNET look super-additive? | **NOT ESTABLISHED**. At one fixed λ, detector + BirdNET is about equal to BirdNET alone (YOLO +0.002, CRNN +0.004, grid +0.016 [−0.001, +0.034]). Shuffling BirdNET's species columns removes the whole gain. So the gain comes from BirdNET's real content. The detector adds little or nothing on top. |
| 4 | DETR detector | RT-DETR is training (epoch 1 val mAP50 0.056; YOLO v2b ended at about 0.3). Result due in the morning. |
| 5 | A zero-shot environmental-sound detector (PANNs) | **STOP** by the gate. Val recording-mean recall 0.22, below the 0.30 floor. Test 0.18, but Jharkhand 0.47. It misses almost all short calls. |
| 6 | Frog / mammal specialists | No frog model with ≥ 3 of our species exists (search result). PANNs as a mammal specialist (dog, cat, human): **KEEP on top of the BirdNET fallback** (+0.041 [+0.0003, +0.107]), but not on top of the plain refit (+0.036 [−0.002, +0.105]). Almost all of it is dog (AP 0.22 → 0.47). |
| 7 | How good must a detector be? | The gain falls steadily as call recall falls: 100% → +0.063, 70% → +0.052, 50% → +0.027, 30% → +0.013 (CI crosses 0). False alarms cost much less than missed calls. |

**The one-line story:** the two-branch design works when the call timing is good (+0.063 to +0.073 over LF-1). It needs **about half the calls found on unseen recordings** before the gain is real. Our detectors find only about 28% on test, which is exactly where the curve says the gain disappears.

---

## WP1 — The full comparison table

**How it was run:**
- Same splits, same Perch ONNX, test = 41 held-out recordings, Jharkhand = the unseen region.
- Ranking = macro AP over species. Bootstrap CIs over recordings (500, seed 1404).
- Precision / recall / F1 all use the same calibration: hierarchical Platt plus one global threshold picked on val. Every row is therefore treated the same way.
- "341" = the 341 species Perch knows. This is the fair column for Perch vs us.

**Key rows** (test, 341 Perch species):

| System | Ranking (cmAP) | Jharkhand | Precision | Recall | F1 | Empty-clip false alarms | vs LF-1 [95% CI] |
|---|---|---|---|---|---|---|---|
| Perch alone | 0.581 | 0.418 | 0.78 | 0.31 | 0.44 | 6% | −0.028 [−0.046, +0.001] |
| Head A alone | 0.398 | 0.289 | 0.55 | 0.42 | 0.48 | 27% | −0.211 |
| **LF-1 (current)** | **0.609** | 0.422 | 0.79 | 0.49 | **0.61** | 17% | — |
| LF-1 refit (NONE) | 0.614 | 0.426 | 0.77 | 0.50 | 0.61 | 17% | +0.005 [−0.004, +0.015] |
| Left branch, simple mean | 0.611 | 0.417 | 0.77 | 0.46 | 0.57 | 16% | +0.003 |
| **LF-1 + BirdNET (fallback)** | 0.621 | **0.467** | 0.78 | 0.53 | 0.63 | 16% | +0.013 [−0.008, +0.024]; Jharkhand +0.046 [+0.007, +0.068] |
| Human timing, two branches, learned (L1) | 0.682 | 0.469 | 0.80 | 0.59 | 0.68 | 17% | **+0.073 [+0.042, +0.093]** |
| Human timing + BirdNET, learned (L3) | 0.681 | **0.498** | 0.79 | 0.58 | 0.67 | 17% | +0.073; Jharkhand +0.076 |
| CRNN detector, learned (L1) | 0.617 | 0.423 | 0.79 | 0.49 | 0.61 | 15% | +0.008 [−0.014, +0.027] |
| **CRNN + BirdNET, learned (L3)** — best automatic | 0.639 | 0.458 | 0.79 | 0.51 | 0.62 | 15% | **+0.031 [+0.001, +0.044]**; Jharkhand +0.037 [+0.011, +0.069] |
| YOLO detector, learned (L1) | 0.609 | 0.415 | 0.78 | 0.48 | 0.59 | 15% | 0.000 |
| YOLO + BirdNET, learned (L3) | 0.635 | 0.451 | 0.79 | 0.50 | 0.62 | 14% | +0.026 [+0.002, +0.035] |

The full table, with all 24 rows (simple mean / max / + BirdNET for each detector), birds / frogs / mammals and CSR, is in `results/plan48/wp1/table.md`.

**How to read it:**
1. **Perch vs us.**
   - On ranking, LF-1 is about +0.03 above Perch; the CI just touches 0.
   - On the actual decision, at the same precision, LF-1 recovers 58% more of the true species (recall 0.49 vs 0.31), so F1 goes from 0.44 to 0.61.
   - Frogs: 0.50 vs 0.35. Perch barely knows our frogs, and Head A fills that gap.
   - This is the honest headline for "is our model better than Perch".
2. **The call branch works with good timing.** With human timing it adds +0.07, the largest gain in the project.
3. **Automatic detectors alone add nothing.** CRNN and YOLO L1 are both at about 0.
4. **The best automatic system** (CRNN + BirdNET) is +0.031 over LF-1. WP3 shows that most of this is BirdNET, not the detector.

**About the number change.** The table reports cmAP on the species each system covers (LF-1 0.597 on all covered species, 0.609 on Perch's 341). Earlier docs reported 0.583 over all 362 columns, a different denominator. Differences within a table are unaffected.

## WP2 — Simple vs learnable, and the variable number of calls

**Rule (doc 48):** LEARNABLE NEEDED if L1 − best(simple mean, simple max) ≥ +0.01 with CI lower bound > 0.

| Call source | L1 − best simple | Decision |
|---|---|---|
| Human timing | +0.028 [+0.010, +0.056] | **LEARNABLE NEEDED** |
| CRNN | −0.003 [−0.013, +0.007] | SIMPLE IS ENOUGH |
| YOLO | −0.000 [−0.011, +0.012] | SIMPLE IS ENOUGH |

**Variable number of calls** (the supervisor's question):
- We pool per species at the logit level (max and mean over calls), so 0 to 10 calls always give one fixed-size vector.
- We also tested adding fixed "slots": 2nd-largest call, 3rd-largest call, and number of calls.

| Source | L2 − L1 (test) | Decision |
|---|---|---|
| Human timing | −0.001 [−0.005, +0.003] | SLOTS ADD NOTHING |
| CRNN | +0.004 [−0.007, +0.019] | SLOTS ADD NOTHING |

So max and mean pooling already capture what the calls carry.

**Interpretation.** Learned weights matter only when the call branch is reliable. Then the model learns to trust it for the right species: recall goes from 0.43 (simple) to 0.59 (learned). With noisy detector boxes there is nothing to learn, so a plain average does as well.

## WP3 — Detector + BirdNET: real interaction or artefact?

**Setup:**
- All candidates refit at one fixed λ = 0.1, so λ selection can't create the effect.
- BirdNET was tested two ways: the original 269 mapped birds, and with its species columns shuffled (a control).

| Detector | NONE | +detector | +BirdNET | +both | +both (BirdNET shuffled) | both − BirdNET alone |
|---|---|---|---|---|---|---|
| YOLO | 0.588 | 0.583 | 0.606 | 0.608 | 0.581 | +0.002 [−0.009, +0.010] |
| Grid | 0.588 | 0.599 | 0.606 | 0.622 | 0.597 | +0.016 [−0.001, +0.034] |
| CRNN | 0.588 | 0.591 | 0.606 | 0.610 | 0.588 | +0.004 [−0.017, +0.018] |

Decision for all three: **NOT ESTABLISHED.**

1. **The "super-additivity" was mostly λ selection.** Earlier, each combination picked its own λ on val. At a fixed λ, both ≈ BirdNET alone.
2. **BirdNET's gain is real content.** With shuffled species columns it vanishes (−0.002), so the extra weights are not just extra free parameters.
3. **Grid + BirdNET is the only near-miss** (+0.016, CI just below 0).
4. **Per species, the extra gain sits almost entirely in birds BirdNET covers** (YOLO: 0.57 of 0.58 summed). That fits BirdNET correcting the bird calls the detector isolates. The effect is too small to claim.
5. **Contamination check.** All our splits come from one source (`ien_a`): field recordings from named Indian contributors, not public xeno-canto uploads. BirdNET is very unlikely to have trained on these clips. This can't be proven 100%.

## WP4 — DETR detector (running)

- **RT-DETR-l** (COCO-pretrained, fine-tuned on our bird call boxes, same data and gate as YOLO v2b):
  - job 18015;
  - about 6 min per epoch, ≤ 50 epochs, patience 10;
  - after epoch 1: val mAP50 0.056.
- **Then:** an all-taxa version (job 18016), then the timing-only full-system run if it passes the gate.
- **Original HF DETR:** run only if RT-DETR trains cleanly (doc 48). It is not started.
- Results will be appended here.

**Run 1 failed (job 18015).**
- Val mAP50 by epoch: 0.056 → 0.175 → 0.171.
- From epoch 4 every loss was NaN. Ultralytics stopped after 4 NaN epochs.
- This is a known RT-DETR instability with mixed precision (AMP) and the automatic learning rate.

**Run 2 (job 18027, then 18028 for the all-taxa version and the full system).**
- Same data and gate as run 1.
- Changes:
  - AMP off;
  - AdamW with lr0 1e-4;
  - 25 epochs, patience 8 (to fit the night).

## WP5 — Zero-shot environmental-sound detector (PANNs CNN14 SED)

- **Frame score:** max over AudioSet's Animal subtree (classes 72–136). Same interval and θ procedure as the CRNN, θ = 0.15 picked on val.

| | Val | Test | Jharkhand | Test, calls < 0.3 s |
|---|---|---|---|---|
| Recording-mean call recall @ IoU 0.3 | **0.224** | 0.178 | 0.465 | 0.002 |

- **Gate (≥ 0.5 proceed, 0.3–0.5 weak, < 0.3 stop): STOP.** The full-system run was cancelled as the rule requires.
- **Why it fails:** AudioSet events are long and loud. Our calls are short and faint, so it finds the long calls but misses almost all short ones.
- It does carry over better to Jharkhand than our trained detectors do (0.47 vs CRNN about 0.5 on val but 0.28 on test). That is mildly useful context, not a result.

## WP6 — Frog and mammal specialists

**Frogs.** Searched model hubs and the literature.
- No pretrained model covers ≥ 3 of our frog species by scientific name.
- Outcome (per doc 48): **no suitable frog model exists for these species.** Head A already gives frogs 0.50 vs Perch's 0.35.

**Mammals.** PANNs maps cleanly to three of our test mammals:
- dog ← Dog, Bark, Howl and similar classes;
- cat ← Cat, Meow and similar classes;
- human ← Speech and similar classes.

It was added like BirdNET (one more learned feature for those 3 species).

| Base | Mammal test cmAP without → with | Difference [95% CI] | Rule (≥ +0.01, CI lower bound > 0) |
|---|---|---|---|
| LF-1 refit | 0.317 → 0.353 | +0.036 [−0.002, +0.105] | NOT KEPT |
| LF-1 + BirdNET (fallback) | 0.324 → 0.366 | +0.041 [+0.0003, +0.107] | **KEEP** |

Per species (AP without → with):

| Species | AP |
|---|---|
| *Canis lupus* (dog) | 0.22 → 0.47 |
| *Felis catus* | 0.07 → 0.08 |
| *Homo sapiens* | 0.04 → 0.06 |

- Jharkhand has no mammals, so its difference is 0.
- **Honest summary:** a borderline keep, driven by one species (dogs). It belongs in the fallback system, but it's a small gain.

## WP7 — How good does a detector need to be? (degraded-oracle curve)

**Setup:**
- Start from the human timing boxes and keep a random fraction of them.
- Add realistic false alarms (CRNN intervals that hit no human call): none / half / all, which is 0 / 0.31 / 0.64 per test window.
- Each version gets the same L1 fit.
- Values below are test cmAP minus NONE.

| Calls kept | No false alarms | 0.31 false alarms/window | 0.64 false alarms/window |
|---|---|---|---|
| 100% | **+0.063** [+0.038, +0.082] | +0.056 [+0.031, +0.076] | +0.051 [+0.025, +0.072] |
| 70% | +0.052 [+0.028, +0.065] | +0.034 [+0.000, +0.059] | +0.040 [+0.013, +0.052] |
| 50% | +0.027 [+0.012, +0.040] | +0.017 [−0.002, +0.037] | +0.027 [+0.006, +0.041] |
| 30% | +0.013 [−0.002, +0.029] | +0.003 [−0.014, +0.020] | +0.007 [−0.014, +0.017] |

**What this answers:**
1. **Missed calls are the bottleneck.** Losing calls costs much more than adding false alarms: 0.64 false alarms per window costs only about 0.01, while dropping to 50% recall costs 0.036.
2. **The target:** about **50% of calls found on new recordings** gives a significant gain of about +0.027. About 70% gives most of the human-timing gain.
3. **Our detectors** find about 0.28 (CRNN) and 0.24 (YOLO) on test. That is the 30% row, where the gain is about 0 — exactly what we observed.

The detectors work on val (0.56–0.57), so the problem is **carrying over to new recordings, not the design.**

Future work is therefore clear: a detector with ≥ 50% call recall on unseen recordings. More labelled recordings from more sites would help it more than a new architecture would.

---

## What changes in the recommended systems

| Role | System |
|---|---|
| **Deliverable now (fallback)** | LF-1 + BirdNET (+ PANNs-dog). Same precision as Perch, recall 0.53 vs 0.31, Jharkhand +0.046 over LF-1. Simple and robust. |
| **Proposed architecture** | Two branches with learned weights. Proven with good call timing (+0.073). Blocked only by detector recall on unseen data. WP7 gives the precise target. |
| **Not pursued** | Zero-shot PANNs as a detector, extra call slots, simple averaging when timing is good. |
