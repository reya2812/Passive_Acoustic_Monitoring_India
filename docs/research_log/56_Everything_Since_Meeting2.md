# 56. Everything done since the meeting-2 transcript (27 Nov → 29 Nov, 04:40)

This doc collects all the work since the supervisor meeting on the two-branch architecture: what was asked, what was run, every result, what is still running, and what is left. The detail lives in docs 48–55; this doc is the single place to read it.

**Rules that held throughout:**
- splits, the Perch 2.0 ONNX and the stored audio were never changed;
- val/test were never augmented;
- every decision rule was written down **before** its result. When a rule turned out to be badly designed, the rule's verdict was kept, and any extra run was labelled **post hoc**;
- bootstrap CIs over recordings (500, seed 1404);
- nothing was pushed to the team repo;
- all heavy compute ran on the Plaksha HPC.

**Two terms used everywhere:**
- **NONE** = the same learned refit without the call branch. It is the fair control for "does the call branch help?".
- **KEEP rule** = test cmAP − NONE ≥ +0.01 with the CI lower bound > 0.

---

## 1. What the meeting asked for, and where it ended up

| # | Supervisor asked for | Work package | Outcome | Doc |
|---|---|---|---|---|
| 1 | One table showing the whole journey (Perch → our fusion → call branch → ensembles → BirdNET → human best case) | WP1 | Done | 49 |
| 2 | Aggregate at the logit level; simple vs learnable ensemble; variable number of calls | WP2 | Done | 49 |
| 3 | Explain *why* detector + BirdNET beats both alone, before claiming it | WP3 | Done: the claim does not hold | 49 |
| 4 | Try DETR for call detection | WP4 | RT-DETR run A done (weak); run B still training | 49, 53 |
| 5 | Detection models built for environmental sounds | WP5 + doc 54 test 3 | PANNs: STOP. BirdNET as a detector: best single detector on test | 49, 55 |
| 6 | Specialist models for frogs and mammals | WP6 + doc 54 addition | No frog model exists; mammal expert = borderline gain from dogs | 49, 55 |
| 7 | Keep a strong fallback in case the detector never works | WP1 row | LF-1 + BirdNET | 49 |
| 8 | Final presentation of the full journey | WP8 | Deck built (`PAM_India_Final_Journey.html` / `.pdf`), explainer in doc 50. Needs one update (see §8). | 50 |
| — | Our own: how good must a detector be? | WP7 | Target found: about 50% of calls on new recordings | 49 |

After that, two more rounds aimed directly at the detector:
- doc 52/53: combine detectors; a robust CRNN;
- doc 54/55: BirdNET as a detector; a learned combiner; other-site data; the mammal expert on the final model.

---

## 2. Round 1: the meeting work packages (night of 27–28 Nov, doc 49)

### WP1: the full comparison table (test; "341" = the species Perch knows)

| System | cmAP (341) | Jharkhand | P | R | F1 | vs LF-1 |
|---|---|---|---|---|---|---|
| Perch alone | 0.581 | 0.418 | 0.78 | 0.31 | 0.44 | −0.028 [−0.046, +0.001] |
| **LF-1 (Perch + Head A, learned fusion)** | 0.609 | 0.422 | 0.79 | 0.49 | 0.61 | — |
| LF-1 + BirdNET (fallback) | 0.621 | **0.467** | 0.78 | 0.53 | 0.63 | +0.013; **Jharkhand +0.046 [+0.007, +0.068]** |
| Human timing, two branches (L1) | 0.682 | 0.469 | 0.80 | 0.59 | 0.68 | **+0.073 [+0.042, +0.093]** |
| CRNN + BirdNET, two branches (L3) | 0.639 | 0.458 | 0.79 | 0.51 | 0.62 | +0.031 [+0.001, +0.044] |

**Headline vs Perch:** at the same precision, LF-1 finds 58% more of the species present (recall 0.49 vs 0.31; F1 0.61 vs 0.44). Frogs score 0.50 vs 0.35.

### The other work packages

| WP | Result |
|---|---|
| **WP2** simple vs learned | With human timing, **learned weights needed** (+0.028 [+0.010, +0.056]). With detector boxes, a simple average is enough. Extra "call slots" (2nd/3rd call, count) add nothing; max and mean pooling over calls handles the variable number of calls. |
| **WP3** detector + BirdNET | **Not established.** At a fixed λ, detector + BirdNET ≈ BirdNET alone. The earlier "super-additive" gain came from λ selection. BirdNET's own gain is real: it disappears when its species columns are shuffled. |
| **WP4** RT-DETR | Run 1 crashed (NaN losses from mixed precision). Run 2 trained stably with AMP off and AdamW. See §3. |
| **WP5** PANNs detector | **STOP** (val recall 0.22). It misses almost all short calls. |
| **WP6** specialists | No pretrained frog model covers ≥ 3 of our species. PANNs as a mammal expert on LF-1 + BirdNET: **KEEP**, mammals +0.041 [+0.0003, +0.107], almost all from dogs (AP 0.22 → 0.47). |
| **WP7** degraded oracle | Gain by share of calls found: 100% → +0.063, 70% → +0.052, **50% → +0.027**, 30% → +0.013 (not significant). False alarms cost little. **Target: find ≥ 50% of calls on new recordings.** |

---

## 3. Round 2: two detector fixes + RT-DETR (28 Nov, docs 52–53)

Our CRNN found 56% of calls on val but only 28% on test, so it doesn't carry over to new recordings.

| Test | Detector test recall | Test false/window | Full system vs NONE | Decision |
|---|---|---|---|---|
| A. Union of YOLO + CRNN, "RECALL" thresholds (pre-registered) | 0.16 | 0.38 | −0.004 | STOP |
| A. Union, own thresholds (UNION-F1, **post hoc**: the rule above was badly designed) | **0.45** | 1.18 | +0.005 [−0.013, +0.022] | NOT KEPT |
| B. Robust CRNN (background swap, contrast, pitch shift) | 0.31 | 0.42 | +0.007 [−0.009, +0.027] | NOT KEPT |

**RT-DETR run A** (trained on half of train, used only to score `train_fit`):
- Best val mAP50 was 0.226; YOLO reached about 0.3.
- Box recall: val 0.40 (WEAK), **test 0.105**.
- Its first evaluation ran out of GPU memory. The fix was to predict in chunks; the evaluation reran successfully.

---

## 4. Round 3: three more detector tests + mammal expert (night of 28–29 Nov, docs 54–55)

| Test | Idea | Gate (val) | Detector test recall | Jharkhand recall | Test false/window | Full system vs NONE | Decision |
|---|---|---|---|---|---|---|---|
| 3 | **BirdNET as a call detector** (no training) | STOP (0.23) | 0.42 | 0.42 | **0.37** | −0.004 [−0.019, +0.009] (post hoc) | NOT KEPT |
| 2 | **Learned combiner** of 4 detectors, false alarms capped at 0.64/window | **PROCEED (0.66)** | **0.43** | **0.55** | 0.45 | +0.002 [−0.015, +0.016] | NOT KEPT |
| 1 | CRNN trained with **other-site data** (Peru only) | — | — | — | — | — | **running** (§6) |
| + | **PANNs mammal expert** on the robust-CRNN L3 | — | — | — | — | mammals +0.043 [−0.003, +0.124]; all +0.004 | NOT KEPT (narrowly) |

**Notes:**
- **Test 3.** BirdNET is the best *single* detector on new recordings, with the fewest false alarms, but it can't see calls shorter than 0.3 s. It gated STOP because val was harder for it than test, the reverse of our own detectors. The rule's verdict stands, and the full-system run is labelled post hoc (doc 54 amendment).
- **Test 2.** Nearly the union's recall at well under half its false alarms, the best Jharkhand recall so far, and it keeps short calls. The detector worked as designed. The full system still didn't move.
- **Test 1.** Only Peru downloaded (21 recordings, 16,482 boxes). After Peru, Zenodo slowed to about 10 KB/s, so Hawai'i (5.8 GB) would have taken days. Test 1 was switched to Peru only before any result (doc 54 amendment 2). Peru is a dense dawn chorus: 92% of windows contain calls.
- **Mammal expert.** Same size of gain as on LF-1 + BirdNET (where it was a narrow KEEP). Dog AP 0.22 → 0.48. It changes no detection decision, so F1 is unchanged.

---

## 5. The main finding of rounds 2 and 3

**Finding more calls did not make the system better.** Across six automatic detectors, test recall ranged from 0.24 to 0.45, yet every full system lands in the same narrow band, and none passes the KEEP rule:

| Two branches + BirdNET (L3), timing from | Detector test recall | **Val cmAP** | Test cmAP | Test cmAP (341) | Jharkhand | F1 |
|---|---|---|---|---|---|---|
| Human timing (best case) | 1.00 | 0.650 | 0.666 | 0.681 | 0.498 | 0.67 |
| **UNION-F1 (YOLO + CRNN)** | 0.45 | **0.623** | 0.624 | 0.637 | 0.481 | 0.62 |
| CRNN (original) | 0.28 | 0.617 | **0.626** | **0.639** | 0.458 | 0.62 |
| Robust CRNN | 0.31 | 0.613 | 0.623 | 0.635 | 0.466 | **0.63** |
| YOLO v2 | 0.24–0.36 | 0.603 | 0.622 | 0.635 | 0.451 | 0.62 |
| Learned combiner | 0.43 | 0.602 | 0.619 | 0.632 | 0.448 | 0.62 |
| BirdNET detector | 0.42 | 0.595 | 0.617 | 0.629 | **0.483** | 0.61 |
| *LF-1 + BirdNET (no call branch)* | — | 0.597 | 0.609 | 0.621 | 0.467 | 0.63 |
| *LF-1* | — | 0.560 | 0.597 | 0.609 | 0.422 | 0.61 |

**What this means:**
1. The WP7 curve predicted about +0.02 to +0.03 for a detector finding 43–45% of calls. We got +0.002 to +0.005. So our detectors do **worse than human timing with random calls removed**, at the same recall.
2. So recall at time-IoU 0.3 is not what limits us. The likely causes, **not yet tested**:
   - **(a)** detectors find the loud, easy calls that Perch already gets from the whole clip, and miss the faint and overlapping calls where the human-timing gain comes from;
   - **(b)** detector boundaries are too loose to give Perch a clean view of the call.
3. The +0.073 with human timing still shows the architecture has real potential.

---

## 6. The final model: picked on val, not test

> **Update (29 Nov, 19:55, doc 57 Amendment 6 / doc 58):** by the same val rule, the final model is now **L3 with a fixed 1 s grid instead of a detector** (1 s crops every 0.5 s, whole clip, BirdNET). Val 0.637 (vs 0.623), test 0.637 (vs 0.624, +0.012 [−0.005, +0.028], not significant), Jharkhand 0.472 (vs 0.481), calibrated F1 0.596 (vs 0.619). The table below is the state before this update.

Picking the "best" row by test would be cherry-picking: all automatic L3 rows are within ±0.007 on test. The principled choice is **the highest val cmAP**, the same rule used for every λ and threshold in the project.

**→ Final model: two branches + BirdNET, learned weights (L3), call timing from UNION-F1 (YOLO v2 + CRNN).**

| | Final model (UNION-F1 L3) | LF-1 + BirdNET (fallback) | LF-1 | Perch alone |
|---|---|---|---|---|
| Val cmAP | **0.623** | 0.597 | 0.560 | — |
| Test cmAP (all / 341) | 0.624 / 0.637 | 0.609 / 0.621 | 0.597 / 0.609 | 0.581 / 0.581 |
| Jharkhand | 0.481 | 0.467 | 0.422 | 0.418 |
| P / R / F1 | 0.79 / 0.51 / 0.62 | 0.78 / 0.53 / 0.63 | 0.79 / 0.49 / 0.61 | 0.78 / 0.31 / 0.44 |
| vs LF-1, test (341) | +0.028 [+0.000, +0.041] | +0.013 [−0.008, +0.024] | — | −0.028 |
| vs LF-1, Jharkhand | **+0.059 [+0.013, +0.086]** | +0.046 [+0.007, +0.068] | — | |
| vs the same system without the call branch | +0.005 [−0.013, +0.022] (not significant) | — | — | |

**How to say it honestly:**
- "Our final model is the two-branch architecture with BirdNET. It is clearly better than LF-1 and Perch on the unseen region (Jharkhand +0.059, significant)."
- "With today's detectors, most of that gain comes from BirdNET; the call branch itself adds a small, not-yet-significant amount."
- "With good call timing, the same architecture gains +0.073."

**Caveats to state:**
- UNION-F1 was itself a post hoc detector setting (doc 52 amendment); its full-system numbers were not seen before it ran.
- **Correction to what was said in chat earlier tonight:** the robust-CRNN L3 was called "the best two-branch model" because it had the best F1. On val it ranks third, and the original-CRNN L3 has slightly higher test cmAP. All of these differences are noise. The val rule above settles the choice.

---

## 7. What ran on the HPC (job ledger)

Account `courses`: hard cap 1800 GPU-minutes; limits of 1 GPU job and 2 running jobs per user. CPU jobs ran next to the GPU job all night, and finished jobs started the next ones automatically through Slurm dependencies.

| Job | What | Ran | Result |
|---|---|---|---|
| 18014, 18017, 18019, 18020 | WP1/2/3, PANNs, WP7, WP6 | 27–28 Nov | doc 49 |
| 18015 | RT-DETR run 1 | 53 min | FAILED (NaN losses) |
| 18072 | RT-DETR run A | 2 h 25 | best val mAP50 0.226 |
| 18074, 18078 | Test A union (pre-registered + post hoc) | 45 + 51 min | NOT KEPT |
| 18171 | Robust CRNN (CPU) + full system | 6 h 20 | NOT KEPT |
| 18190 | Robust CRNN half B on GPU (swapped in automatically) | 22 min | done |
| 18189 | Test 3: BirdNET detector (32 CPU shards) | 16 min | gate STOP |
| 18214 | Test 1 features (4 sites) | 60 min | FAILED: download too slow |
| 18215 | Test 2: learned combiner + full system | 47 min | NOT KEPT |
| 18222 | BirdNET detector full system (post hoc) | 40 min | NOT KEPT |
| 18225 | Test 1 features, Peru only | 5 min | 15,120 windows |
| 18228 | Mammal expert on the robust-CRNN L3 | 4 min | NOT KEPT (narrowly) |
| **18192** | **RT-DETR run B (all taxa) → eval → full system** | **running, 5 h 19 so far** | §8 |
| **18188** | **Test 1 GPU training (Ta_x, Tb_x)** | waits for 18192 | §8 |
| **18216** | **Test 1 full system** | waits for 18188 | §8 |

---

## 8. Still running, and what's left

**Running now (as of 04:40):**

| Job | State | Expected done |
|---|---|---|
| RT-DETR B (18192) | Epoch 11 of 25, about 25 min per epoch. Best val mAP50 **0.405 at epoch 9**, far better than run A's 0.226. Early stop after 8 epochs with no improvement. | Training ~7:00 AM (early stop) to ~10:20 AM (all 25 epochs). Eval + full system about 1–1.5 h later. |
| Test 1, Peru (18188 → 18216) | Waiting for the GPU | ~9:30 AM to ~1 PM |

Based on everything above, both are expected to land in the same band as the other detectors.

**Left to do (writing, no compute):**
1. Add RT-DETR B and test 1 to docs 53/55 when they finish.
2. A one-page final-model results sheet (§6 table plus per-taxon numbers).
3. Update the deck (`PAM_India_Final_Journey.html` / `.pdf`):
   - the final model changes from LF-1 + BirdNET to the UNION-F1 two-branch L3;
   - add the detector slide row for rounds 2–3 and the "recall isn't enough" finding.
4. Final report and hand-over package (no team data).
5. Optional: an end-to-end demo of the final model on one recording (about 20 min of CPU).

---

## 9. How to improve from here

**First, diagnose, because the next fix depends on it** (each about 1–2 h of CPU):
1. **Gain attribution.** Rerun the human-timing oracle on (i) only the human boxes our detector found and (ii) only those it missed. If the gain is in the missed calls, cause (a) in §5 is confirmed.
2. **Boundary test.** Shift and stretch the human boxes by the detector's typical timing error and rerun. If the gain collapses, cause (b) is confirmed.

**Then fix what the diagnosis points to:**

| If the problem is | Fix |
|---|---|
| Faint/overlapping calls missed | Train the detector with extra weight on overlapping and quiet calls, and judge it on those calls, not on all calls. |
| Loose boundaries | A boundary-refinement step, or fixed padding around each detection when cropping. |
| Perch's view of short crops | Train a small classifier head on Perch embeddings of **training call crops** instead of using frozen Perch on crops. This is likely the biggest model-side gain. |

**Smaller, independent improvements:** fold in the mammal expert (dogs); ensemble several Head A seeds; data from more sites if a faster source is found.

---

## 10. Files

| What | Where |
|---|---|
| Plans (rules fixed before results) | docs 48, 52, 54 (with amendments) |
| Results | docs 49, 53, 55 |
| Deck and explainer | `PAM_India_Final_Journey.html` / `.pdf`, doc 50 |
| Raw outputs | `results/plan48/`, `results/plan52/`, `results/plan54/` (on the HPC under `~/pam_india/`) |
| New code since the meeting | `src/b64*`, `b66`, `b69`–`b76`, `hpc_p52_*`, `hpc_p54_*` |
