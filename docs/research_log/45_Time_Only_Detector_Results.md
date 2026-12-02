# 45 — Time-only call detector: results (against the doc 42 rules)

Run 2026-11-27, Plaksha HPC. Every scoring run passed the coverage audit (`b61`): no missing windows.
- Features: job 17769.
- Training: job 17770 (Ta, then Tb).
- Full system: job 17774.
- Stage 1: job 17767, re-run in 17773.

Reference points (test cmAP):

| System | test | Jharkhand |
|---|---|---|
| LF-1 | 0.583 | 0.422 |
| NONE refit control | 0.588 | 0.426 |
| Human call timing (ceiling, doc 41) | 0.651 (+0.063 vs NONE) | +0.043 vs NONE |

## Stage 1 — YOLO v2 boxes used for timing only: **NOT YET**

- Test 0.590. vs NONE +0.002 [−0.018, +0.017]; Jharkhand −0.001; CSR 0.000.
- With pitch limits (doc 38) it was −0.005. Dropping pitch moves it to about zero, not to a gain.

## Stage 2 — dedicated 1-D detector (CRNN on log-mel, 10 ms frames, all call types)

### Detector gate: **PROCEED**

The gate measure is Tb's val recording-mean time recall @ 0.3: **0.563**.

| Model | Trained on | θ (val) | Best val frame AP |
|---|---|---|---|
| Ta | det half of train (14,905 call windows + 3,371 empty) | 0.60 | 0.539 |
| Tb | all train (30,795 call windows + 6,349 empty) | 0.55 | 0.606 |

Tb, time-IoU ≥ 0.3:

| | Val | Test | Jharkhand |
|---|---|---|---|
| Recording-mean recall (all call types) | **0.56** | 0.28 | 0.40 |
| Pooled recall | 0.52 | 0.34 | 0.38 |
| Precision (underestimate) | 0.40 | 0.52 | 0.35 |
| Bird pooled recall | 0.74 | 0.37 | 0.38 |
| Calls < 0.3 s | 0.35 | **0.32** | 0.22 |
| Frogs | 0.37 | 0.34 | — |
| Mammals | 0.51 | 0.37 | — |
| Intervals per window with no call | 0.54 | 0.33 | 0.82 |

Compared with YOLO v2b on test:
- short calls much better: 0.32 vs 0.04;
- it also finds frogs;
- bird time recall lower: 0.37 vs 0.53;
- the val→test gap is the same story: 0.56 vs 0.28 per recording.

### Full system with Tb intervals (Ta on `train_fit`): **NOT YET**

| Minus NONE | Diff | 95% CI |
|---|---|---|
| test cmAP | +0.003 | [−0.018, +0.018] |
| Jharkhand | −0.003 | [−0.014, +0.009] |
| CSR | −0.002 | [−0.013, +0.008] |

- Test cmAP 0.590. vs LF-1: +0.008 [−0.016, +0.023].
- Windows with ≥ 1 detected interval: val 51%, test 50%, Jharkhand 58%.
- Within test windows that have intervals: +0.007 vs LF-1 (CI includes 0).
- Share of the human-timing gain kept: about **4%** (+0.003 ÷ +0.063).

## Reading

1. **Neither detector reproduces the human-box gain**:
   - YOLO with pitch limits −0.005;
   - YOLO timing only +0.002;
   - the 1-D time detector +0.003;
   - human timing **+0.063**.
2. Both detectors find about **one in three test calls per recording**. Val looks about twice as good, so the detectors still fit recording-specific patterns.
3. **There is a gap between "finds calls" and "helps ranking"** that recall alone doesn't explain. Even where intervals are found, the gain is near 0. Two likely reasons, both untested:
   - **Human boxes point only at calls of the labelled species.** A detector also fires on unlabelled birds, insects and noise, and the per-call branch then scores those. The human box is a hint about *which* sound matters, not just *where* a sound is.
   - **Missed calls fall back to the whole clip.** At ~30% recall, most labelled calls never reach the per-call branch.

## Suggested next diagnostic (cheap, no training)

A **degraded-oracle curve**: take the human timing boxes and:
- keep only a random fraction (100 / 70 / 50 / 30%) of them;
- add random or detector false-alarm intervals at a matching rate.

Re-run the same fit for each. This shows how much recall and precision a detector needs to keep most of the +0.063, and whether the false alarms or the misses cost more. That tells us whether improving the detector is realistic, or whether the call branch needs a species hint (e.g. only keep intervals where Perch's top species changes).

## Files

- Detector: `results/time_detector/hpc/{Ta,Tb,eval_Ta,eval_Tb}/`.
- Full system: `results/step3/hpc/sed/eval/`.
- Stage 1: `results/time_detector/hpc/yolo_time/`.
- Code: `src/b58`–`b60`, `src/hpc_sed_*.sh`, `src/hpc_yolo_time.sh`.
