# 53. Results: detector-fix tests (doc 52)

Test A (combining detectors) is complete. Test B (robust CRNN) and RT-DETR are still queued and will be added here.
Raw outputs: `results/plan52/`.

## Test A: YOLO v2 + CRNN combined

### Detector stage (time recall at IoU 0.3, recording mean; false = intervals per window matching no call)

| Detector | Val recall | Test recall | Jharkhand recall | Test false/window |
|---|---|---|---|---|
| CRNN alone (doc 45) | 0.56 | 0.28 | 0.40 | 0.64 |
| YOLO alone (timing only, all-taxa boxes) | 0.62 | 0.36 | 0.60 | 0.65 |
| **Union, own thresholds (UNION-F1)** | 0.69 | **0.45** | **0.67** | 1.18 |
| Union, "RECALL" thresholds (chosen by the fixed rule) | 0.48 | 0.16 | 0.34 | 0.38 |

- **UNION-F1 progress mark:** "closer to target" (0.45 ≥ 0.40). This is the first automatic detector near the 50% target on test.
- **The fixed rule chose UNION-RECALL.** That was a design error, explained in the doc 52 amendment: the ≤ 0.32 false-interval cap *raised* the thresholds. UNION-F1 was then run post hoc and is labelled as such.

### Full system (timing-only call branch, learned weights)

**vs NONE**, the same refit without the call branch (b47; rule: KEEP if ≥ +0.01 with CI lower bound > 0):

| Detector | Test vs NONE | Jharkhand vs NONE | CSR | Decision |
|---|---|---|---|---|
| UNION-RECALL (pre-registered) | −0.004 [−0.021, +0.010] | −0.009 | −0.056 | **STOP** |
| UNION-F1 (post hoc) | +0.005 [−0.013, +0.022] | +0.008 [−0.018, +0.030] | −0.008 | **NOT KEPT** |
| CRNN alone (doc 45), for reference | +0.003 [−0.018, +0.018] | | | NOT YET |

**vs LF-1**, WP1-style rows (b64), test on Perch's 341 species:

| UNION-F1 row | Test | Jharkhand | vs LF-1 test | vs LF-1 Jharkhand |
|---|---|---|---|---|
| Two branches, learnable (L1) | 0.619 | 0.434 | +0.010 [−0.011, +0.034] | +0.012 |
| Two branches + BirdNET, simple mean (S3) | 0.643 | 0.453 | +0.034 [+0.008, +0.049] | +0.031 [+0.013, +0.057] |
| **Two branches + BirdNET, learnable (L3)** | 0.637 | **0.481** | +0.028 [+0.000, +0.041] | **+0.059 [+0.013, +0.086]** |
| Fallback (LF-1 + BirdNET), for reference | 0.621 | 0.467 | +0.013 | +0.046 |

**WP3 check** (call branch + BirdNET vs BirdNET alone, fixed λ):

| Detector | Difference | Decision |
|---|---|---|
| UNION-F1 | +0.004 [−0.015, +0.021] | NOT ESTABLISHED |
| UNION-RECALL | −0.003 | NOT ESTABLISHED |

### What it means

1. **Recall went up a lot.** Combining the detectors raised test call recall from 0.28 to 0.45. In the full system, though, the gain is only +0.005, much less than the WP7 curve predicts for about 45% recall (about +0.02 to +0.03).
2. **Likely reasons** (not tested):
   - **Twice the false alarms.** UNION-F1 has 1.2 false intervals per window, about twice the highest level WP7 tested.
   - **Looser timing.** Detector intervals count as "found" at time-IoU 0.3, but they are looser than human boxes, so the call view is less clean.
   - **No short calls from YOLO.** YOLO adds almost nothing for calls under 0.3 s.
3. **Best Jharkhand result so far.** UNION-F1 + BirdNET (learned) reaches Jharkhand 0.481: +0.059 over LF-1 and +0.014 over the fallback. The fallback comparison is not significant (the WP3 check says not established), so it stays a lead, not a claim.

**Bottom line for test A:** combining detectors fixes much of the recall gap on paper. It does not yet turn into a significant full-system gain.

## Test B: robust CRNN (done, 29 Nov 00:15)

**How it ran:**
- Ta_r trained on CPU (job 18171).
- Tb_r trained on GPU (backup job 18190, 22 min; best val frame AP 0.609). The same script and settings were used, and the job swapped it in automatically before the CPU job reached that step.
- Score coverage was complete: 20,966 of 20,966 windows.

### Detector stage

| Detector | Val recall | Test recall | Jharkhand recall | Test false/window (no-call windows) |
|---|---|---|---|---|
| CRNN, original (doc 45) | 0.56 | 0.28 | 0.40 | |
| **CRNN, robust (Tb_r)** | 0.58 | **0.31** | 0.41 | 0.42 |

- **Gate: PROCEED.** Val recall is 0.576; Ta_r's is 0.551.
- **Progress mark: not reached.** Test recall 0.31 is below the 0.40 "closer to target" mark. The training changes raised test recall by only about 3 points.
- **Birds:** test recording-mean recall is 0.36.

### Full system (pre-registered rule)

**vs NONE (b47):** test +0.007 [−0.009, +0.027], Jharkhand +0.004 [−0.009, +0.016], CSR +0.006. The rule needs ≥ +0.01 with CI lower bound > 0 → **NOT KEPT** (b47 prints STOP).

**vs LF-1, b64 rows** (test on Perch's 341 species):

| Robust CRNN row | Test | Test (341) | Jharkhand | P / R / F1 |
|---|---|---|---|---|
| Two branches, simple mean (S1) | 0.606 | 0.618 | 0.428 | 0.78 / 0.40 / 0.52 |
| Two branches, learnable (L1) | 0.610 | 0.622 | 0.430 | 0.79 / 0.47 / 0.59 |
| Two branches + BirdNET, simple mean (S3) | 0.624 | 0.637 | 0.445 | 0.78 / 0.40 / 0.53 |
| **Two branches + BirdNET, learnable (L3)** | 0.623 | 0.635 | 0.466 | 0.78 / 0.53 / 0.63 |
| Fallback (LF-1 + BirdNET), for reference | 0.609 | 0.621 | 0.467 | 0.78 / 0.53 / 0.63 |

- **vs LF-1 (b47):** +0.012 [−0.006, +0.031].
- **WP2:** SIMPLE IS ENOUGH, +0.004 [−0.003, +0.016].
- **WP3 (call branch + BirdNET vs BirdNET alone, fixed λ):** test 0.6064 vs 0.6062, about +0.000 → **NOT ESTABLISHED**. With the BirdNET labels shuffled, the combination drops to 0.590.

### What it means

- Training the CRNN to expect new soundscapes moved test recall from 0.28 to only 0.31.
- The full-system gain stayed about the same as the original CRNN's (+0.007 vs +0.003).
- L3 reaches 0.635 on 341 species, but it gets there through BirdNET. It is level with the fallback on Jharkhand, and the call branch adds nothing on top of BirdNET.
- **Conclusion:** augmentation alone does not close the gap between seen and new recordings. Combining detectors (test A, 0.45) remains the best route to more recall.

## RT-DETR (training done for run A; evaluation pending)

**Run A (job 18072), 28 Nov:**
- Resumed from its last checkpoint and trained stably with no NaN losses.
- Early stopping ended training at epoch 21. The best val mAP50 was **0.226 at epoch 13** (mAP50-95 0.136). YOLO v2 reached about 0.3, so RT-DETR is a weaker box detector here.
- **The evaluation step crashed.** It ran out of GPU memory: b51 sent 256 images at 1024 px in a single predict call.
  - Fix: b51 now predicts in chunks of 16 at 1024 px. This changes inference memory only, not the outputs.
  - The evaluation reruns at the start of the all-taxa job (18192), before training.

**Run A evaluation (rerun inside job 18192, 29 Nov):**

| | Val | Test | Jharkhand |
|---|---|---|---|
| Recording-mean box recall @ IoU 0.3 | 0.398 | **0.105** | 0.373 |
| Box precision @ IoU 0.3 | 0.25 | 0.19 | 0.47 |

- **Gate: WEAK** (0.30–0.50).
- Run A is the copy trained on half of train. It is used only to score `train_fit`; the formal gate is run B on val.
- On test it finds about 1 call in 10, far below YOLO and the CRNN.
- Calls under 0.3 s are found 26% of the time on val and 4% on test.

**All-taxa version (job 18192):**
- Running now: training B, then evaluation B, then the full system (tag `rtdetr_time`).
- On all of train an epoch takes about 25 min, so 25 epochs need up to about 10 h (less if early stopping triggers). That spends most of the remaining GPU budget; see the note on the `courses` cap below.

**GPU budget note.** The HPC `courses` account has a hard cap of 1800 GPU-minutes, and 690 had been used by 23:15 on 28 Nov. The job's time limit was cut to 17 h so it would fit.

## RT-DETR B (job 18192, done 29 Nov 07:16)

- Training stopped early after 17 epochs (best at epoch 9; box mAP50 on the val images 0.405 for the saved best.pt, with a peak of 0.412 at epoch 16).
- **Detector gate: WEAK.** Val box recall@0.3 0.49, time recall 0.61, recording-mean recall 0.43 (< 0.50). Test recall@0.3 0.17 (time recall 0.32), Jharkhand 0.41.
- Full system (L1, `rtdetr_time`): test 0.585, vs NONE **−0.003 [−0.023, +0.012] → STOP**; vs LF-1 +0.002; Jharkhand +0.011 vs LF-1 (n.s.).
- RT-DETR does not beat the existing detectors and is not carried forward.
