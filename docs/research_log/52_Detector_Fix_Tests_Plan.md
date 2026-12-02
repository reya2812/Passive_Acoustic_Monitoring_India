# 52. Two tests aimed at the detector bottleneck (plan and rules, fixed before any result)

**Why these tests.** Doc 49 WP7 showed the two-branch design needs a detector that finds about 50% of calls on new recordings. Ours find about 28% (CRNN) and 24% (YOLO) on test. These two tests go after that number directly.

Both run on the HPC on CPU only, because the one GPU slot is busy with RT-DETR. Inputs:

| Input | Path |
|---|---|
| Splits | unchanged |
| Perch ONNX | unchanged |
| Call boxes | `data/sed_feats/eval_boxes.csv` (all taxa) |
| Recall measure | recording-mean time recall at time-IoU 0.3 (as in docs 45 and 48) |

## Test A: combine the detectors (YOLO v2 + CRNN)

`src/b72_det_union.py` and `src/hpc_p52_union.sh`.

**Method:**
- Each detector gives call intervals (timing only).
- The two sets are pooled. Overlapping intervals (time-IoU ≥ 0.5) are merged by keeping the stronger one, scored as confidence ÷ that detector's threshold. At most 10 per window.

**Two threshold settings, both picked on val only:**

| Setting | Threshold per detector |
|---|---|
| F1 | Its own earlier val-picked threshold |
| RECALL | The lowest threshold whose val false intervals stay ≤ 0.32 per window |

Two detectors × 0.32 stays within 0.64 per window, the level WP7 showed costs only about 0.01.

**Chosen setting (fixed now):** UNION-RECALL if its val false intervals per window are ≤ 0.64; otherwise UNION-F1.

**Who scores which windows:**
- Train_fit windows get intervals from the detectors that never saw them (CRNN Ta + YOLO v2a).
- Val, test and Jharkhand windows get them from CRNN Tb + YOLO v2b.

## Test B: train the detector for new recordings (robust CRNN)

`src/b59_sed_train.py --robust` and `src/hpc_p52_robust.sh`.

Same CRNN, data, epochs and checkpoint rule as doc 45, plus three training-only changes:
1. **Background swap (70% of windows).** Mix in an empty window from a *different* recording, 15 dB quieter up to equally loud. Labels stay valid because the background has no calls. This simulates new soundscapes.
2. **Random contrast.** Multiply by 0.7–1.3.
3. **Pitch shift.** Shift by up to ±3 mel bands, on half of the windows.

Intervals and threshold come from b60, exactly as for the original CRNN (val F1).

## Rules (both tests)

1. **Detector gate:**

   | Val recording-mean recall | Gate |
   |---|---|
   | ≥ 0.50 | PROCEED |
   | 0.30–0.50 | WEAK |
   | < 0.30 | STOP |

   On STOP, the full system is not run.
2. **Detector progress** (descriptive, the number that matters): test recording-mean recall vs the original CRNN's 0.28.
   - **"Closer to target"** if test recall ≥ 0.40.
   - **"Reaches target"** if ≥ 0.50.
3. **Full system:** timing-only call branch + learned weights, scored like doc 45 and doc 49.
   - **KEEP** if test cmAP − NONE ≥ +0.01 with CI lower bound > 0 (b47).
   - Also reported:
     - the WP1 table rows (b64, vs LF-1);
     - the WP3 check of call branch + BirdNET vs BirdNET alone at fixed λ (b66), which counts as "adds to the fallback" only if ≥ +0.01 with CI lower bound > 0;
     - Jharkhand.
4. Nothing here changes after results come in. Any extra analysis gets marked as post hoc.

## Order

1. **RT-DETR** (GPU, jobs 18027 → 18028) keeps its slot.
2. **Tests A and B** are CPU jobs. The HPC lets two jobs run at once, so they queue behind each other when RT-DETR is running.

Results will go in doc 53.

---

## Amendment (28 Nov, 11:10, after the test A detector numbers, before any full-system result)

**What went wrong with the threshold rule.** The "RECALL" setting was meant to *lower* thresholds. But both detectors' own F1 thresholds already give more than 0.32 false intervals per window on val (CRNN 0.57, YOLO 0.81). So the ≤ 0.32 cap *raised* the thresholds instead. The fixed rule then picked UNION-RECALL, which finds *fewer* calls (test 0.16) than UNION-F1 (test 0.45).

**What we do about it:**
- The original rule stands. Its full-system run (UNION-RECALL, tag `union`) is reported as planned.
- **Post hoc, labelled as such:** UNION-F1 also goes through the full system (tag `union_f1`, `src/hpc_p52_union_f1.sh`), with the same full-system rule.
  - It finds 0.45 of calls on test (Jharkhand 0.67), against the old CRNN's 0.28.
  - Cost: 1.2 false intervals per window, about twice the highest level tested in WP7.
- Its detector numbers were seen before this run; its full-system numbers were not.
