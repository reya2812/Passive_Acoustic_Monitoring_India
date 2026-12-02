# 34 — Step 2 results: bird call detector

Plan: doc 33, including its amendment.

Run:
- Plaksha HPC, Slurm job 17661, RTX PRO 6000 MIG 2g.48gb, 22 min, 2026-11-27.
- YOLO11s at image size 640. Early-stopped at epoch 29; the best epoch was 19 (val mAP50 0.48).
- The Mac backup run was stopped by the user after 1 epoch and is not reported.
- Code: `src/b49`–`b52`. Outputs: `results/detector/hpc/` (detections for every window: `eval/pred_boxes.csv`).

**Bug found and fixed before reading the result.**
- The first scoring looked for val windows under a folder name that `windows.csv` does not use. The confidence pick therefore saw no val boxes and fell back to the lowest cut-off (0.05).
- Re-scored from the same saved detections with the pick fixed. The buggy file is kept as `metrics_buggy_conf.json`.

## Gate: **PROCEED** (by the pre-registered rule), but only just, and test is much worse

The confidence cut-off picked on val is 0.125 (val F1@0.3 0.53).

| Bird boxes | Val | Test | Jharkhand |
|---|---|---|---|
| Recall, IoU ≥ 0.3 (gate measure) | **0.52** | **0.19** | 0.25 |
| Recall, IoU ≥ 0.5 | 0.46 | 0.10 | 0.18 |
| Recall, time only, IoU ≥ 0.3 | 0.64 | 0.37 | 0.32 |
| Precision, IoU ≥ 0.3 (underestimate) | 0.20 | 0.24 | 0.40 |
| Predicted boxes per window with no labelled bird box | 0.70 | 0.50 | 0.49 |
| Mammal recall (zero-shot) | 0.23 | 0.47 | — |

The gate needs val recall ≥ 0.50, so it passes. On test, the same measure is in the **STOP** range (< 0.30).

## Why val looks much better than test (diagnostic, b52)

**One region carries val.** Uttarakhand is 847 of 2,451 val bird boxes, at recall 0.93. Elsewhere the detector does poorly in both val and test:

| Region | Val recall | Test recall |
|---|---|---|
| Uttarakhand | 0.93 | 0.09 |
| Karnataka | 0.10 | 0.09 |
| Tamil Nadu | 0.36 | — |
| Kerala | — | 0.15 |
| Telangana | — | 0.56 |
| Jharkhand | — | 0.25 |

Uttarakhand val is high and Uttarakhand test is low, so this is recording-level, not region-level. Median per-recording recall: val 0.44, test 0.32, Jharkhand 0.00.

Other patterns:
- **Short calls are missed everywhere.** Recall is 0–0.06 for calls ≤ 0.1 s and 0.04–0.46 for 0.1–0.3 s.
- **High-pitched calls (8–16 kHz)** are found in val (0.77) but not in test (0.17) or Jharkhand (0.10).
- **Species not seen in the detector's training half** are found less often (test 0.16 vs 0.19).

## What this means

- The detector, as trained, **finds about 1 in 5 test bird calls**. That is far from the human boxes that gave doc 32's +0.047.
- Step 3, as pre-registered, would most likely keep little of that gain. A STOP there would say "this detector is not good enough", not "the architecture does not work".
- Likely fixes, untested:
  - train on more recordings and regions: the detector saw only half of train (531 recordings);
  - a frequency scale that gives short and high calls more pixels (mel, or higher time resolution);
  - pick the threshold per region or recording instead of one global one.
