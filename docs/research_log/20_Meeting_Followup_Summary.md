# What we did after the supervisor meeting (7 action points)

*Summary written 17 November 2026. It covers docs 15–19 (16–17 November). Details, code and full tables are in each doc.*

## The 7 points and where each stands

| # | Meeting point | Status | Doc | One-line result |
|---|---|---|---|---|
| 1 | Learnable / context-dependent calibration | Done → **STOP** | 16 | No calibration method fitted on val helped (best +0.006 F1). The missed species are absent from val, so this is a data problem. |
| 1b | *(follow-up)* Learned fusion weights instead of searched ones | Done → **ADOPTED** | 17 | Weights learned on train match the searched ones (cmAP 0.583 vs 0.582). After calibration, test F1 goes 0.611 → 0.647. |
| 2 | Family-wise and class-wise metrics | **Done** | 15 | 68% of misses are in species we already rank well. Mammals are fine once the bats are excluded. Frogs gain most from fusion. |
| 3 | Overlap between calls of the same species (DETR angle) | **Done (analysis)**; detector not built | 15, 18 | Only 1 real same-species overlap in test: the rest are bout boxes drawn around call boxes. A detector is feasible for birds. |
| 4 | Nicer tables | **Done** | 15 | `results/breakdown_lf1/tables.md` (current LF-1 system, re-run 18 Nov); the older doc 11 version is in `results/breakdown/`. |
| 5 | Context-aware modelling | Done → **STOP** (promising) | 16, 17, 19 | Within-window context: no gain. Across-window context: +0.02 cmAP on all three evaluation sets, but the test CI includes 0. |
| 6 | FFT / audio-signature inputs | **Answered by data check**, not run | 18 | Audio stops at 16 kHz, and the test bats have 0 training boxes, so FFT cannot fix the bats. |
| 7 | Literature review (AST, PaSST, PANNs, BEATs, HTS-AT, DETR) | **Done** | 18 | General-audio transformers lose to Perch on birds. Most borrowable: context models, detect-then-name detectors, prototypes, MixIT. |

**Project system now:** **learned fusion LF-1 + hierarchical Platt calibration + p ≥ 0.3** (doc 17). It replaces the doc 11 system with searched weights.

## Headline numbers: system before vs after the meeting

| Test | Doc 11 system (before) | **LF-1 system (now)** | Δ [95% CI] |
|---|---|---|---|
| cmAP | 0.582 | 0.583 | +0.001 [−0.011, +0.014] |
| Precision | 0.755 | **0.780** | |
| Recall | 0.512 | **0.554** | |
| Micro-F1 | 0.611 | **0.647** | +0.036 [−0.007, +0.086] |
| Top-1, single-species windows | 0.762 | **0.773** | |
| Empty-window false alarms | 19.0% | **17.9%** | |
| test_region cmAP / F1 | 0.417 / 0.456 | 0.422 / 0.447 | level |

How we worked: every experiment had its pass mark written down **before** running (docs 16, 17, 19). Splits, test data and Perch were not changed.

---

## Point 2 + 4: where the system works and fails (doc 15)

| test, by taxon | Species | macro AP [95% CI] | Perch alone | P | R | F1 |
|---|---|---|---|---|---|---|
| Birds | 68 | 0.621 [0.57, 0.71] | 0.610 | 0.87 | 0.49 | 0.62 |
| Frogs | 7 | 0.492 [0.43, 0.74] | 0.346 (3 spp) | 0.49 | 0.44 | 0.47 |
| Mammals | 7 | 0.358 [0.21, 0.45] | 0.414 (5 spp) | 0.92 | 0.88 | 0.90 |
| Mammals, same 5 species as Perch | 5 | **0.499** | 0.414 | | | |

*(Doc 11 system. On the current LF-1 system: birds 0.626 / F1 0.61, frogs 0.497 / **F1 0.68**, mammals 0.315 / F1 0.90. See the doc 15 update and `results/breakdown_lf1/tables.md`.)*

- **The threshold is the problem, not the ranking.** 686 of 1,007 test misses are in species with AP ≥ 0.7. Of the 18 species that rank well but are rarely detected, 14 are never detected.
- **Mammals:** the low macro AP comes from 2 bats with no signal. On matched species, the system gets 0.50 vs Perch's 0.41 (the Nov 16 deck was corrected).
- **Frogs:** fusion helps most here (0.65 vs Perch 0.35 on the species Perch knows), but frog precision is the worst of any taxon (0.49).
- **Fragile per-species numbers:** 49 of 83 test species occur in only one test recording. AP is barely related to training size (ρ = 0.07).

## Point 3: same-species overlap (docs 15, 18)

- With the team's 0.05 s rule, 566 same-species pairs overlap (the earlier "6,032" was mostly frog pulses that only touch).
- In test and test_region, **83 of 84 same-species "overlaps" are bout boxes nested around call boxes**. Only **1** is two real calls overlapping. Train has at most 219.
- Overlap between *different* species (time only) is a real weak spot: recall is 0.29 vs 0.52 on clean windows.
- **So DETR cannot be evaluated on the current labels.** It needs a call-level set with the bout boxes removed.
- Doc 18 found this is feasible for birds: all 15,026 train bird boxes have time and frequency bounds. Frog boxes mostly lack frequency bounds.

## Point 1: learnable calibration (doc 16) → STOP

| test | Micro-F1 | Δ vs doc 11 [95% CI] |
|---|---|---|
| V0 global p ≥ 0.3 (doc 11) | 0.611 | |
| V1 per-species thresholds, shrunk | 0.616 | +0.006 [−0.003, +0.017] |
| V2 group thresholds | 0.611 | +0.001 |
| V3 species traits + window context | 0.606 | −0.005 |
| **V4 window context (val pick)** | 0.595 | **−0.015 [−0.033, +0.006]** |

- Pass mark: +0.02 F1 with CI > 0. **Failed.**
- **Why:** 16 of the 18 well-ranked but missed species have **zero val positives**, so no rule tuned on val can reach them. Per-species thresholds got better the more they were pulled back to the global one.

## Point 1b: learned fusion weights (doc 17) → ADOPTED

Your point: fusion weights hand-searched on val do not make a model.

- **What changed.** Each species now has learned weights, `s = a·Perch + c·head + b`, trained on **train**. They are pulled toward taxon-shared values.
- **What val does.** It only picks the penalty.
- **Key fix: out-of-fold head scores on train.** The head scores 0.979 cmAP on its own training windows but 0.380 on windows it never saw. A combiner trained on the in-sample scores would trust the head blindly, which is likely why the old stacking attempt failed.

| cmAP | Searched (doc 10) | **Learned LF-1** | Δ [95% CI] |
|---|---|---|---|
| test | 0.582 | 0.583 | +0.001 [−0.011, +0.014] |
| test_region | 0.417 | 0.422 | +0.005 [−0.007, +0.022] |

- **The learned model trusts Perch more** than the searched weights did. Perch's share of the score spread:

  | | Searched | Learned |
  |---|---|---|
  | Birds | 0.42 | 0.73 |
  | Frogs | 0.03 | 0.35 |
  | Mammals | 0.51 | 1.00 |

- **The window-gated version (LF-2) was worse:** −0.007.
- **After the same calibration, detection improved on test** (table at the top). test_region is level.

## Point 5: context-aware modelling (docs 16, 17, 19) → STOP, promising

| Kind of context | Where | Result |
|---|---|---|
| Within the window: loudness, chorus size, rank in window | Doc 16, V4 | −0.015 F1 |
| Within the window: embedding gate on fusion | Doc 17, LF-2 | −0.007 cmAP |
| **Across windows: neighbours + recording max/mean, learned per species** | **Doc 19** | **+0.02 cmAP everywhere, CI includes 0** |

| cmAP | LF-1 | **+ temporal context** | Δ [95% CI] |
|---|---|---|---|
| val | 0.524 | 0.542 | +0.018 |
| test | 0.583 | 0.603 | +0.020 [−0.010, +0.043], P(>0) 0.88 |
| test_region | 0.422 | 0.439 | +0.017 [−0.007, +0.037], P(>0) 0.90 |

- Pass mark: test CI lower bound > 0. **Failed, so LF-1 stays.**
- This is still the most consistent gain we have: the same size on all three evaluation sets.
- **Known weak spots:**
  - groups with 1–2 species got extreme weights;
  - recordings with < 5 windows get slightly worse.
- A v2 would need a new rule written before it runs.

## Point 6: FFT / audio-signature inputs (doc 18) → not worth running

| Bat label | Train / test boxes | Box frequency band |
|---|---|---|
| *Taphozous melanopogon* | 0 / 27 | 11.8 → **16.0 kHz** |
| *Tadarida aegyptiaca* | 0 / 16 | 14.0 → **16.0 kHz** |

- The audio is sampled at 32 kHz, so nothing above 16 kHz exists. The bat boxes are cut off at that limit.
- The test bats have **no training data**, and no input format can learn an unseen species.
- An FFT / linear-frequency branch could still help the 12–16 kHz band (insects, some frogs).
- **The bats need labelled ultrasonic recordings: a data request, not a model.**

## Point 7: literature review (doc 18)

| Family | Papers | Verdict for us |
|---|---|---|
| Spectrogram classifiers | PANNs, AST, PaSST, HTS-AT, BEATs | Not now. BirdSet shows general-audio models lose to Perch-style bird models. They need a GPU. |
| Spectrogram object detectors | DETR (beluga 2024), RF-DETR / YOLO (birds 2025–26), BatDetect2, SEDT, YOHO | Yes for birds, as **detect-then-name**: the detector finds calls, Perch + LF-1 names them. DETR alone failed at classification in the beluga study. |
| Front ends | PCEN, MixIT separation | MixIT can sit before frozen Perch: max score over separated tracks. Costly on our machine. |
| Context / few-shot | BirdCLEF+ 2026 sequence models over Perch, prototype networks | Context was tested in doc 19. Prototypes for rare species are untested. |

## Lessons across all of this

1. **Val does not predict test well on this split.** It happened in docs 13, 16 and 17. Pre-registered pass marks kept us from over-claiming.
2. **The main limit is data, not method.** Species missing from val, single-recording species, bats with no train data, and few frequency bounds for frogs.
3. **Frozen Perch is hard to beat by adding modules on top.** Gains come from using it better (learned fusion, context across windows), not from heads on its features.

## Open next steps (need a team decision)

| Next step | Unblocks | Needs |
|---|---|---|
| Temporal context v2 (fixes written down before running) | Point 5 | Nothing; cheap |
| Detect-then-name pilot on bird spectrograms (bout boxes removed) | Point 3 / DETR | CPU pilot; GPU for DETR proper |
| Call-level / fully labelled test set | Points 1, 3 | Annotation time |
| Re-split, or a recalibration set covering missed species | Point 1 | Team decision (splits are frozen) |
| Ultrasonic bat recordings | Point 6 | Data from the team |
| Update the Nov 16 deck to the LF-1 system | Reporting | — |

## Files

| Doc | Code | Results |
|---|---|---|
| 15_Breakdown_and_Overlap.md | src/b25–b28 | results/breakdown/ (doc 11), results/breakdown_lf1/ (current), results/overlap/ |
| 16_Learnable_Calibration.md | src/b29 | results/calibration_v2/ |
| 17_Learned_Fusion.md | src/b30, b31 | results/learned_fusion/, results/calibration_lf1/, results/lf1_system_compare/ |
| 18_Literature_Review_Spectrogram_Methods.md | — | — |
| 19_Temporal_Context.md | src/b32 | results/temporal_context/ |
