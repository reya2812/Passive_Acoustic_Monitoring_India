# 37 — Detector v2: results (against the doc 35 rules)

Run 2026-11-27 overnight on the Plaksha HPC (rtx partition, one GPU).
- v2a: job 17667, 20 epochs, best at epoch 10.
- v2b: job 17668, 15 epochs, best at epoch 5. Both early-stopped with patience 10.

Metrics: `results/detector_v2/hpc/eval_v2{a,b}/metrics.json`.

## Gate (val recording-mean recall @ IoU 0.3, threshold picked on val)

| Model | Trained on | Conf | **Val rec-mean** | Gate |
|---|---|---|---|---|
| v1 (doc 34, re-scored) | det_train half | 0.125 | 0.451 | (WEAK on this measure) |
| v2a | det_train half | 0.075 | 0.493 | WEAK |
| **v2b** | all train | 0.05 | **0.572** | **PROCEED** |

By doc 35's rule, **v2b is used for step 3** (val / test / test_region boxes), and v2a supplies the boxes on `train_fit`, which it never saw.

## Reported alongside (scored once, not used for any choice)

| | v1 | v2a | v2b |
|---|---|---|---|
| test rec-mean recall@0.3 | 0.342 | 0.257 | 0.241 |
| test pooled recall@0.3 | 0.19 | 0.22 | 0.27 |
| test time-only recall@0.3 | 0.37 | 0.41 | 0.53 |
| test_region rec-mean recall@0.3 | 0.285 | 0.445 | 0.505 |
| test_region pooled recall@0.3 | 0.25 | 0.42 | 0.47 |
| test recall, calls < 0.3 s | — | 0.10 | 0.04 |
| val mammal recall (zero-shot) | — | 0.27 | 0.46 |

## Reading

- **Jharkhand (new region) improved a lot**: recording-mean recall went from 0.29 to 0.51. Denoising plus more data generalises better to a new site.
- **Test pooled and time-only recall improved** (0.19 → 0.27; 0.37 → 0.53). But **test recording-mean recall fell** (0.34 → 0.24). The gains sit in a few recordings with many calls, while many test recordings with few boxes are still missed.
- **Very short calls (< 0.3 s) on test are still almost never found** (0.04). This is the main remaining weakness.
- Val-to-test gap stays large (0.57 vs 0.24). The detector still learns recording-specific patterns. Doc 32's ceiling assumed perfect boxes; step 3 will show how much survives.
- Precision at IoU 0.3 is 0.15–0.35, an underestimate because unlabelled calls count as false.

## Honest caveats

- The v2 changes were partly motivated by test diagnostics (stated in doc 35 before running).
- The gate, model and threshold were picked on val only. Test was scored once per model.
