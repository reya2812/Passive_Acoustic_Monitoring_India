# 54. Three more tests aimed at the detector (plan and rules, fixed before any result)

Written 29 Nov, about 01:00, after doc 53's test B result and before any run in this doc.

## Why these tests

- **The detector is the bottleneck.** With human call timing the two-branch design gives +0.073 (doc 49). With automatic detectors it gives about +0.005 (doc 53).
- **What failed:** augmentation alone, in the robust CRNN, moved test recall only from 0.28 to 0.31.
- **What helped:** combining detectors reached 0.45, but at 1.2 false alarms per window.

Each test goes after one cause.

| Test | Idea | Cause it targets |
|---|---|---|
| 1 | Train the CRNN on calls from **other sites** too | Too few sites in training |
| 2 | **Learned combination** of detectors, capped at 0.64 false alarms per window | Union recall is good but too noisy |
| 3 | **BirdNET** as a ready-made call-timing detector | Our detectors don't transfer; BirdNET is trained on many sites |

Unchanged from doc 52:
- splits, Perch ONNX and stored audio;
- the call boxes (`data/sed_feats/eval_boxes.csv`, all taxa);
- the recall measure: recording-mean time recall at time-IoU 0.3.

## Test 1: other-site training data

`src/b75_ext_sites.py` and `src/b59_sed_train.py --extra`.

**Data.** Four public Cornell Lab datasets (CC BY 4.0, Zenodo), with every bird call boxed by experts. The user approved the download (12.8 GB).

| Site | Zenodo record |
|---|---|
| Peru, Amazon | 7079124 |
| Hawai'i | 7078499 |
| Sierra Nevada | 7050014 |
| Southern Sierra Nevada | 7525805 |

**Windows and labels:**
- Each recording is cut into 5 s windows.
- Features are identical to ours (b58).
- A frame's label is 1 if any box covers it.

**Training pool:**
- All windows with calls, plus an equal number of empty windows.
- Capped at 40,000 windows (seed 1404).

**Training:**
- The same CRNN, epochs and checkpoint rule as doc 45, not robust.
- Extra-site windows are added **1:1** with our own training windows: "a" (det) → Ta_x, "b" (det + fit) → Tb_x.
- Checkpoint and threshold are picked on **our val** only. No external window is used for evaluation.

**Then:** b60 intervals → gate → full system (tag `crnn_ext`).

## Test 2: learned combination with a false-alarm cap

`src/b74_det_stack.py`.

**Sources** (timing only):

| Source | From |
|---|---|
| CRNN | doc 45 |
| Robust CRNN | doc 52 |
| YOLO v2 | detector v2 |
| BirdNET activity | test 3 |

- **Candidates:** each source's intervals at **half** its own val threshold.
- **Features per candidate:** source; normalised score; duration; distance to the window edge; how many *other* sources agree (time-IoU ≥ 0.3); their best score; candidate count in the window.

**Model:**
- A gradient-boosted classifier, trained on train_fit candidates.
- Train_fit candidates come from models that never saw those windows. Their probabilities come from 5-fold cross-fitting grouped by recording, so they're honest.

**Output per window:** time-NMS 0.5, top 10.

**Threshold τ:** the **lowest** τ whose val false intervals per window are ≤ 0.64.
- Lowering τ only adds intervals, so this maximises recall under the cap.
- This avoids the doc 52 error, where per-detector caps raised thresholds.

**Then:** gate → full system (tag `stack`).

## Test 3: BirdNET activity detector

`src/b73_birdnet_activity.py`.

**Segment scores:**
- BirdNET scores 3 s segments with centres every 0.25 s along each recording.
- Segment score = the highest sigmoid over all BirdNET animal labels. Non-animal labels are dropped: engine, noise, human and so on.

**Frame score at time t**, over the segments covering t:
- **MIN:** sharp timing, because a call lights up every segment that covers it.
- **MEAN:** smoother.

**MIN vs MEAN** is chosen on **val only**, by b60's F1.

**Then:**
- Threshold and intervals as b60, with a low grid down to 0.02, because BirdNET's scores sit low.
- BirdNET never saw our data, so the same boxes serve train_fit and val/test.
- Gate → full system (tag `bnact`).

## Rules (all three tests, as doc 52)

1. **Detector gate:** val recording-mean recall ≥ 0.50 PROCEED; 0.30–0.50 WEAK; < 0.30 STOP. On STOP the full system is not run.
   - Exception: test 2 still uses a stopped test 3 detector as one of its sources, because the combiner decides how much to trust each source.
2. **Detector progress** (descriptive): test recall vs the original CRNN's 0.28. **"Closer to target"** if ≥ 0.40; **"reaches target"** if ≥ 0.50. Also reported: test false intervals per window.
3. **Full system:** timing-only call branch + learned weights.
   - **KEEP** if test − NONE ≥ +0.01 with CI lower bound > 0 (b47).
   - Also reported: the b64 rows vs LF-1 and the fallback, Jharkhand, and the WP3 check against BirdNET alone.
4. Nothing here changes after results come in. Extra analysis is labelled post hoc.

## Order and compute

| Step | Job | Runs on |
|---|---|---|
| Test 3 | BirdNET activity → full system | CPU, now |
| Test 2 | after test 3 | CPU |
| Test 1, features | when the download finishes | CPU |
| Test 1, training | after RT-DETR B frees the GPU (about 22 min per model) | GPU |
| Test 1, full system | after training | CPU |

The `courses` GPU cap (1800 GPU-minutes) allows test 1's training after RT-DETR B. Results go in doc 55.

---

## Amendment (29 Nov, 01:25, after test 3's detector numbers, before any full-system result)

**What happened.** The pre-registered rule chose MIN, which had the better val F1. MIN then gated **STOP**: val recall 0.23. On test, however, MIN finds **0.42** of calls with only 0.37 false intervals per window, against 0.28 for the original CRNN. That reaches the "closer to target" mark.

**Why the gate disagrees with test.** BirdNET never trained on any of our recordings, so val is no more "familiar" to it than test. The gate was designed for detectors trained on our data, where val sits closer to training than test does.

**What we do:**
- The rule stands: test 3 is STOP, and its pre-registered full system is not run.
- **Post hoc, labelled as such:** the same MIN detector goes through the same full system (tag `bnact_posthoc`, `src/hpc_p54_bnact_posthoc.sh`), judged by the same KEEP rule.
- Test 2 already uses MIN as a source, as fixed above.

## Amendment 2 (29 Nov, 02:35, before any test 1 result)

**What happened.** Only Peru downloaded (2.3 GB, 21 recordings, 16,482 boxes). After Peru, Zenodo slowed to about 10 KB/s, so Hawai'i (5.8 GB) would take days. The feature job (18214) waited its 60 minutes and stopped, as written.

**What we do:**
- Test 1 runs on **Peru only**: `src/hpc_p54_extfeat2.sh` (job 18225), `b75 --sites peru`.
- Peru has 15,120 windows. The pool rule is unchanged (calls + equal empties, cap 40,000), so the pool is smaller than planned.
- Everything else in test 1 stays as fixed above: training, 1:1 mixing, val-only picks, gate, KEEP rule.
- One site instead of four makes this a weaker test of "more sites". A null result here does **not** rule the idea out.

## Addition (29 Nov, 03:30, before the run): mammal expert on the final two-branch model

**Why.** The user is presenting the robust-CRNN two-branch + BirdNET model (L3) as the final model. PANNs as a mammal expert (dog, cat, human) was a KEEP on LF-1 + BirdNET (doc 49 WP6), but was never tried on L3.

**What.** `src/b76_l3_panns.py`, job `src/hpc_p54_l3pn.sh`:
- **Base:** L3 = refit + robust-CRNN V5 (`results/plan52/crnn_robust/scores`) + BirdNET.
- **With:** L3 + PANNs (`results/plan48/panns_mammals`, kind PN; non-mapped species 0).
- Same b47 fit, λ picked on val for each, unchanged PANNs scores.

**Rule (same as doc 48 WP6):** KEEP if mammal test cmAP difference ≥ +0.01 with CI lower bound > 0.

**Also reported:** all-species test cmAP difference, Jharkhand difference (no mammals there, so expected ≈ 0), CSR, per-species AP for the 3 mapped mammals, and calibrated P / R / F1 for both models.

Mammals have 7 test species, so the CI will be wide. Most of any gain is expected to come from dogs.
