# 55. Results: the three detector tests of doc 54

Raw outputs: `results/plan54/`; full systems in `results/plan52/<tag>`.

## Test 3: BirdNET activity detector (done, 29 Nov 01:16)

BirdNET scored 30,279 windows, using overlapping 3 s segments every 0.25 s.

| Variant | Val recall | Test recall | Jharkhand recall | Test false/window (no-call windows) | Calls < 0.3 s (test) |
|---|---|---|---|---|---|
| **MIN (chosen on val F1, as pre-registered)** | 0.23 | **0.42** | 0.42 | **0.37** | 0.00 |
| MEAN | 0.41 | 0.44 | 0.41 | 1.01 | 0.00 |
| CRNN, original (doc 45), for reference | 0.56 | 0.28 | 0.40 | 0.64 | |

**Gate: STOP** (val 0.23), so the pre-registered full system was not run.

**What it shows:**
1. **BirdNET is the best single detector on new recordings so far.** It finds 0.42 of test calls, against 0.28 for our CRNN and 0.36 for YOLO, with fewer false alarms (0.37 per window). Combining detectors earlier reached 0.45, but with 1.18 false alarms per window.
2. **Val is harder for BirdNET than test.** Its val bird recall is only 0.33. For our own detectors it's the other way round: they look good on val and drop on test.
3. **It misses short calls entirely.** BirdNET's 3 s segments are too coarse for calls under 0.3 s.

**Post hoc** (doc 54 amendment): the MIN detector goes through the full system anyway, as tag `bnact_posthoc`, job 18222.

### Post hoc full system (done 03:49)

**b47:**
- V5 λ = 0.1; test cmAP 0.584.
- **vs NONE: −0.004 [−0.019, +0.009]**; Jharkhand +0.012 [−0.014, +0.039]; CSR +0.004.
- **NOT KEPT**, even post hoc. WP3: NOT ESTABLISHED.

**b64 (test):**

| System | cmAP | cmAP (341) | Jharkhand | Birds | Mammals | P | R | F1 | Empty FA |
|---|---|---|---|---|---|---|---|---|---|
| LF-1 + BirdNET (fallback) | 0.609 | 0.621 | 0.467 | 0.640 | 0.452 | 0.78 | 0.53 | 0.631 | 16% |
| BirdNET-timing L3 | 0.617 | 0.629 | **0.483** | 0.650 | 0.434 | 0.80 | 0.49 | 0.609 | 14% |
| Robust-CRNN L3 (doc 53) | **0.623** | **0.635** | 0.466 | **0.655** | 0.457 | 0.78 | **0.53** | **0.631** | 17% |

**What it shows:** BirdNET timing gives the highest Jharkhand cmAP of any system (0.483), but lower F1 and recall. None of this is significant. The robust-CRNN L3 stays the best all-round two-branch model.

## Test 2: learned combination (detector done, 29 Nov 02:20)

Four sources (CRNN, robust CRNN, YOLO v2, BirdNET MIN), gradient-boosted combiner, τ = 0.40 (the lowest τ with val false/window ≤ 0.64).

| | Val recall | Test recall | Jharkhand recall | Test false/window | Calls < 0.3 s (test) |
|---|---|---|---|---|---|
| **Learned combination** | **0.66** | **0.43** | **0.55** | **0.45** | 0.29 |
| BirdNET MIN alone (test 3) | 0.23 | 0.42 | 0.42 | 0.37 | 0.00 |
| Union of detectors (doc 53) | 0.69 | 0.45 | | 1.18 | |
| CRNN, original (doc 45) | 0.56 | 0.28 | 0.40 | 0.64 | |

**Gate: PROCEED** (val 0.66). Detector progress: **closer to target** (test 0.43 ≥ 0.40).

**What it shows:**
1. **Nearly the union's recall at well under half its false alarms** (0.45 vs 1.18 per window). This is what the test aimed for.
2. **Best Jharkhand recall of any detector so far** (0.55).
3. Unlike BirdNET alone, it keeps short calls (0.29 found).

### Full system (tag `stack`, done 03:04)

**b47 (pre-registered rule):**
- V5 picked λ = 0.1.
- Test cmAP 0.590. vs LF-1 +0.007 [−0.015, +0.021].
- **vs NONE: +0.002 [−0.015, +0.016]**; Jharkhand −0.009 [−0.023, +0.011]; CSR −0.052 [−0.072, −0.025].
- **Decision: NOT KEPT.** WP3: NOT ESTABLISHED.

**b64 table (test):**

| System | cmAP | cmAP (341 spp) | Jharkhand | Birds | P | R | F1 | Empty-clip false alarms |
|---|---|---|---|---|---|---|---|---|
| LF-1 | 0.597 | 0.609 | 0.422 | 0.626 | 0.79 | 0.49 | 0.607 | 17% |
| LF-1 + BirdNET (fallback) | 0.609 | 0.621 | **0.467** | 0.640 | 0.78 | **0.53** | **0.631** | 16% |
| Stack L1 (two branches, learnable) | 0.605 | 0.616 | 0.417 | 0.633 | 0.79 | 0.48 | 0.594 | 15% |
| Stack L3 (+ BirdNET, learnable) | 0.619 | 0.632 | 0.448 | 0.651 | 0.78 | 0.52 | 0.623 | 17% |
| Robust CRNN L3 (doc 53), for reference | **0.623** | **0.635** | 0.466 | **0.655** | 0.78 | **0.53** | **0.631** | 17% |

**What it shows:**
- **A better detector did not give a better system.** Test recall rose from 0.31 (robust CRNN) to 0.43, at similar false alarms (0.45 vs 0.42 per window). Yet the full system is level with or slightly below the robust CRNN version, and Jharkhand is lower (0.448 vs 0.466).
- **Recall at time-IoU 0.3 is not the whole story.** Human timing gave +0.073 (doc 49), and two detectors with very different recall (0.31 vs 0.43) give the same result. So detector recall at this level does not predict the system gain.

## Test 1: other-site training data (pending)

Peru only (doc 54 amendment 2).

**Features done (03:09):** 21 recordings, 15,120 windows. 92% of windows contain a call, and 85% of frames are inside a box: Peru is a dense dawn chorus, far busier than our recordings. So the pool is all 15,120 windows, with fewer empty windows than the 1:1 rule intended.

Steps: features (18225), then GPU training after RT-DETR B (18188), then the full system (18216).

## Addition: PANNs mammal expert on the final two-branch model (done 03:53)

Robust-CRNN L3 with vs without PANNs (dog, cat, human). λ = 0.1 for both.

| | Without | With | Difference [95% CI] |
|---|---|---|---|
| **Mammal test cmAP (rule)** | 0.328 | 0.372 | **+0.043 [−0.003, +0.124]** |
| All-species test cmAP | 0.623 | 0.626 | +0.004 [−0.0001, +0.014] |
| Jharkhand | | | 0 (no mammals there) |
| CSR | | | 0 |
| Precision / recall / F1 | 0.78 / 0.53 / 0.631 | same | 0 |

Per species (test AP): dog 0.22 → 0.48; cat 0.08 → 0.10; human 0.06 → 0.09.

**Decision: NOT KEPT, narrowly** (CI lower bound −0.003). It is the same size of gain as on LF-1 + BirdNET (+0.041, a narrow KEEP in doc 49), almost all from dogs. With 7 test mammals, the two results are effectively the same: a consistent, borderline improvement for dogs that doesn't change any detection decision.

## Test 1: CRNN trained with Peru external data (jobs 18188 + 18216, done 29 Nov 08:56)

- **Detector gate (val, θ 0.50): PROCEED**, recording-mean time recall 0.534. Test pooled time recall 0.44 (birds 0.46), Jharkhand 0.45 (rec-mean 0.48); precision 0.51 test.
- **Full system (`crnn_ext`)**:

| System | Val | Test | Jharkhand | F1 |
|---|---|---|---|---|
| L1 (two branches) | 0.554 | 0.608 (b47: 0.593) | 0.431 | 0.594 |
| L3 (+ BirdNET) | — | 0.623 / 0.635 (341 spp) | 0.467 | 0.609 |

- **Rule (b47): V5 vs NONE test +0.005 [−0.015, +0.021] → NOT KEPT** (STOP). vs LF-1 +0.010 [−0.015, +0.027].
- External data raised detector recall (val 0.53, test 0.44 vs 0.24–0.45 before) but, as for every other detector, the full system stays at ~0.62. Same pattern as doc 58: more recall ≠ more gain.
- The final model (UNION-F1 L3, picked on val in doc 56) is unchanged.
