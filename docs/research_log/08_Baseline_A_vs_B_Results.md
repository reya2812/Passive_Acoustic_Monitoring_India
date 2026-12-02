# Baseline A vs Baseline B: frozen Perch 2.0, without vs with mixing augmentation

*Team protocol (START_HERE.md), repo commit e8cab67. Run 2026-11-13. All numbers below are generated from `results/team_baselines/metrics.json` by `src/b13_report_tables.py`; none are typed by hand.*

## Setup (one paragraph for the slide)

Both baselines use the **same frozen Perch 2.0 ONNX model** (SHA-256 `bf0c8467…`), the **same windows and labels** (`IENWindows`, team splits, 362-species vocabulary), the **same input normalisation** (`perch_normalize`, applied after mixing) and the **same head**: a one-vs-rest logistic regression on standardised 1536-d embeddings, positives up-weighted per class, L2 chosen on val cmAP. **Baseline A** trains on the 37,144 real train windows. **Baseline B** trains on 2 fixed epochs of `IENWindows(train, MixConfig(p_mix=0.5))` (cost option (b), seed 1404): 37,182 of 74,288 items are mixtures (a 1–5 s piece of another recording pasted at −6 to +6 dB, labels = union). Val, test and test_region are never augmented. Evaluation: val 7,882 / test 2,756 / test_region 773 windows. Uncertainty: 500× bootstrap over recordings, paired, for B − A.

## Headline

| | Baseline A | Baseline B | B − A [95% CI] |
|---|---|---|---|
| test cmAP | 0.387 | 0.365 | −0.022 [−0.040, +0.001], P(B > A) = 0.04 |
| test_region cmAP | 0.289 | 0.274 | −0.015 [−0.038, +0.006], P(B > A) = 0.07 |
| val cmAP | 0.456 | 0.457 | +0.001 |

**Mixing did not improve the frozen-Perch baseline.** On test, B is 2.2 points lower in cmAP, and the CI only just touches zero. On held-out-region test the difference is smaller and not significant. On val the two are the same.

## What the numbers say

1. **B trades precision for recall, mainly where calls overlap.** At val-tuned thresholds, B's test recall is higher on every overlap slice: 2 species 0.33 → 0.44, time-only overlap 0.27 → 0.40, time–frequency overlap 0.31 → 0.38, cross-taxon 0.30 → 0.40. Precision falls from 0.24 to 0.17, so micro F1 drops from 0.33 to 0.26. The ranking metric (cmAP) improves only on the hardest slices (3+ species 0.193 → 0.215, cross-taxon 0.307 → 0.322). In short, mixing taught the head to say "several species" more readily, not to separate them better.
2. **The zero-shot Perch logits beat both trained heads on cmAP.** On the 341 species Perch can name: test 0.581 vs A 0.398 / B 0.374. The heads win on per-window ranking (sample mAP 0.71 vs 0.59; single-species top-1 0.72 vs 0.48) because they learn which species occur at these sites. Perch's own classifier ranks each species across windows better, because the heads see few examples per species.
3. **Unseen species are impossible for a trained head.** 11 test species have no train window. A and B score ~0.00 on them, while Perch logits score 0.61 on the 9 of them it can name. The head-only baselines need a fallback for these.
4. **Region shift is the largest effect in the table.** cmAP falls from val to test to test_region for every model (A 0.46 → 0.39 → 0.29). That drop is several times larger than the A vs B difference.
5. **Per taxon:** frogs are where the heads beat Perch (0.49 vs 0.35, 7 vs 3 classes). Perch's frog coverage is poor (problem P1 in 07), and the heads learn the local frogs. Birds and mammals favour Perch.
6. **False alarms stay high:** 65–67% of empty test windows (92–98% in test_region) get at least one detection at val thresholds. Some of these are probably real unlabelled calls, because the labels are not exhaustive.

## Why might mixing not help here? (hypotheses for the failure-analysis slide)

- **Linear head on a pooled embedding.** Perch's embedding of a mixture is not the sum of the two clips' embeddings, and a single linear layer per class cannot undo that. Mixing will probably pay off only once the model can change its features (fine-tuning, or attention over Perch's spatial embedding).
- **Union labels on short, quiet pastes.** The partner piece is 1–5 s at −6 to +6 dB. The partner's label is kept whenever any of its calls is pasted (100% of mixed items kept at least one), even when that call is short or masked. This adds label noise.
- **Only K = 2 fixed epochs and one mixing seed.** Variance across seeds has not been measured yet.
- **The pool of partners for B is the same 37k windows.** Mixing adds combinations, not new species or sites, so it cannot help with the region shift that dominates the errors.

## Problems found (updates to 07)

| # | Problem | Evidence | Effect |
|---|---|---|---|
| P1 | Perch label gap (21 species, mostly Western Ghats frogs) | name map | heads beat Perch on frogs |
| P4′ | Mixing does not fix overlap ranking with a frozen embedding | overlap slices: recall up, cmAP flat or down | B ≈ A − 0.02 |
| P5 | Region / contributor shift dominates | val → test → test_region cmAP | larger than any A/B gap |
| P6 | Many empty-window detections at val thresholds | 65–98% | needs calibration; labels are incomplete |
| P7 | Few examples per species, so linear heads trail Perch's own classifier on cmAP | same-class table | combine the two (see below) |
| P9 | 11 test species never seen in train | unseen cmAP ≈ 0 | a head-only system cannot find them |
| P10 | **Threshold bug, found and fixed in this run** (details below) | v1 vs v2 thresholds | v1 precision, micro F1 and empty-window rates were wrong; cmAP unaffected |

### Threshold rule (fixed during this run)

Thresholds are tuned per class on val (maximum F1). In the first evaluation, 8 species that have val windows but **no train windows** (e.g. *Pedostibes tuberculosus*, *Nyctibatrachus kempholeyensis*) got a constant score from the head. Max-F1 on all-tied scores picks "fire on everything", so every empty window "detected" those 8 species. That gave precision 0.04 and a 100% empty-window false-alarm rate. The fixed rule (v2) is in `thresholds()` in `b12_team_baselines.py`:
- Classes never seen in train never fire.
- Classes with no usable val tuning fall back to probability 0.5 for the heads, and to the median tuned threshold for Perch logits (unchanged from v1).

Threshold-free metrics (cmAP, AUROC, sample mAP, top-k, the bootstrap) are identical in v1 and v2. The v1 output is kept in `results/team_baselines_v1_thresholds/`. **Baseline 1 (07) checked:** re-scored with the v2 rule, it changes by at most 0.02 on any threshold metric. 1b only covers species with at least 5 training windows, so the tie bug could not occur there. 07's numbers, including its 79–96% empty-window rate, stand.

## Mitigations to propose (experiments, not claims)

| Target | Experiment | Metric |
|---|---|---|
| P7, P9 | Combine Perch logits and the head: use logits for species Perch knows and the head elsewhere, or feed the logits to the head as features | cmAP on all classes, unseen cmAP |
| P4′ | Apply mixing where features can change: fine-tune the last Perch block, or use a small attention head on the spatial embedding (16×4×1536), A vs B again | overlap-slice cmAP |
| P4′ | Mixing variants: only keep the partner label above a loudness/length cut; p_mix 0.25; 3+ seeds | B − A CI |
| P5 | Per-site embedding normalisation; leave-one-state-out | test_region cmAP |
| P6 | Per-class calibration on val (Platt); listen to a sample of "false" alarms | precision at fixed recall |

## Caveats

- Frog teams were split by recording night, so frog sites appear in both train and test. Frog numbers may be optimistic.
- The labels are not exhaustive, so some "false positives" are real calls.
- The 113 `ien_bg` windows are excluded (no audio shared; `IENWindows` uses ien_a only).
- K = 2 epochs, one mixing seed. Instead of the torch training loop from START_HERE, the head is a convex logistic regression, which is equivalent for a frozen encoder plus a linear head; duplicating data does not change it (per-class weights are normalised).
- L2 grid {0.1, 0.3, 1, 3}: A chose 0.1, B 0.3. A extra check at L2 = 0.03 for A gave a lower val cmAP (0.454 vs 0.456), so 0.1 is not an artefact of where the grid ends.
- The bootstrap CIs for each model are skewed upward. Resampling recordings drops rare classes, and those tend to have low AP. Only the paired **B − A** interval should be used for the comparison.
- These Baseline A numbers differ from my earlier Baseline 1 (07) because the protocol changed: team windows (2.5 s hop, 20% empty sample), team labels, team vocabulary and `perch_normalize`.

## Files

`results/team_baselines/`: `metrics.json` (everything), `tables.md`, `per_species.csv` (per class, per model, per split), `B_mixture_metadata.csv` (every training item: mixed or not, partner, segment, dB, labels), `windows_eval.csv`, `scores.npz`, `heads.npz`, `run.log`. Code: `src/b11_extract_team.py` (features), `src/b12_team_baselines.py` (fit and evaluate), `src/b13_report_tables.py` (tables), `src/b04_baseline1.py` (logistic-regression solver).

## Full tables

### Main table

| Split | Model | cmAP | sample mAP | AUROC | micro F1 | macro F1 | P / R | top-1 / top-5 (single) | seen cmAP (n) | unseen cmAP (n) |
|---|---|---|---|---|---|---|---|---|---|---|
| val | Perch logits (ref.) | 0.515 | 0.635 | 0.976 | 0.405 | 0.556 | 0.27 / 0.80 | 0.58 / 0.69 | 0.524 (48) | 0.405 (4) |
| val | Baseline A | 0.456 | 0.799 | 0.904 | 0.438 | 0.487 | 0.31 / 0.73 | 0.77 / 0.87 | 0.521 (55) | 0.004 (8) |
| val | Baseline B | 0.457 | 0.791 | 0.910 | 0.298 | 0.492 | 0.19 / 0.71 | 0.76 / 0.86 | 0.522 (55) | 0.009 (8) |
| test | Perch logits (ref.) | 0.581 | 0.586 | 0.964 | 0.551 | 0.392 | 0.51 / 0.61 | 0.48 / 0.56 | 0.577 (68) | 0.608 (9) |
| test | Baseline A | 0.387 | 0.711 | 0.862 | 0.332 | 0.272 | 0.24 / 0.51 | 0.72 / 0.85 | 0.446 (72) | 0.004 (11) |
| test | Baseline B | 0.365 | 0.691 | 0.854 | 0.259 | 0.253 | 0.17 / 0.57 | 0.71 / 0.83 | 0.420 (72) | 0.008 (11) |
| test_region | Perch logits (ref.) | 0.418 | 0.706 | 0.900 | 0.328 | 0.314 | 0.24 / 0.52 | 0.66 / 0.81 | 0.452 (39) | 0.250 (8) |
| test_region | Baseline A | 0.289 | 0.565 | 0.791 | 0.174 | 0.162 | 0.11 / 0.39 | 0.50 / 0.65 | 0.347 (39) | 0.008 (8) |
| test_region | Baseline B | 0.274 | 0.541 | 0.787 | 0.147 | 0.182 | 0.09 / 0.42 | 0.48 / 0.62 | 0.327 (39) | 0.015 (8) |

### Per taxon (test): cmAP · macro F1 (number of classes)

| Model | Birds | Frogs | Mammals | Other |
|---|---|---|---|---|
| Perch logits (ref.) | 0.610 · 0.409 (68) | 0.346 · 0.367 (3) | 0.414 · 0.262 (5) | 0.125 · 0.000 (1) |
| Baseline A | 0.399 · 0.269 (68) | 0.491 · 0.433 (7) | 0.232 · 0.178 (7) | 0.000 · 0.000 (1) |
| Baseline B | 0.374 · 0.249 (68) | 0.481 · 0.441 (7) | 0.210 · 0.142 (7) | 0.001 · 0.000 (1) |

### Slices (test): cmAP / recall at val thresholds

| Slice | windows | positives | Perch logits (ref.) | Baseline A | Baseline B |
|---|---|---|---|---|---|
| snr_bin=0-6 | 452 | 503 | 0.513 / 0.55 | 0.279 / 0.47 | 0.260 / 0.54 |
| snr_bin=6-12 | 375 | 552 | 0.673 / 0.65 | 0.345 / 0.47 | 0.332 / 0.51 |
| snr_bin=<0 | 384 | 510 | 0.528 / 0.48 | 0.296 / 0.36 | 0.298 / 0.41 |
| snr_bin=>12 | 485 | 529 | 0.650 / 0.73 | 0.606 / 0.76 | 0.560 / 0.81 |
| polyphony=1 | 1320 | 1209 | 0.525 / 0.64 | 0.396 / 0.67 | 0.383 / 0.70 |
| polyphony=2 | 280 | 564 | 0.563 / 0.56 | 0.327 / 0.33 | 0.290 / 0.44 |
| polyphony=3+ | 96 | 321 | 0.536 / 0.56 | 0.193 / 0.25 | 0.215 / 0.29 |
| overlap_type=none | 1287 | 1184 | 0.508 / 0.64 | 0.380 / 0.66 | 0.367 / 0.69 |
| overlap_type=same_class_only | 41 | 41 | 0.791 / 0.76 | 0.960 / 0.98 | 0.943 / 1.00 |
| overlap_type=time_freq | 285 | 688 | 0.587 / 0.57 | 0.335 / 0.31 | 0.306 / 0.38 |
| overlap_type=time_only | 83 | 181 | 0.513 / 0.53 | 0.252 / 0.27 | 0.221 / 0.40 |
| cross_taxon=False | 2562 | 1625 | 0.554 / 0.61 | 0.379 / 0.58 | 0.357 / 0.62 |
| cross_taxon=True | 194 | 469 | 0.497 / 0.59 | 0.307 / 0.30 | 0.322 / 0.40 |

### Slices (test_region): cmAP / recall at val thresholds

| Slice | windows | positives | Perch logits (ref.) | Baseline A | Baseline B |
|---|---|---|---|---|---|
| snr_bin=0-6 | 123 | 158 | 0.374 / 0.42 | 0.247 / 0.30 | 0.232 / 0.35 |
| snr_bin=6-12 | 125 | 148 | 0.357 / 0.44 | 0.263 / 0.32 | 0.237 / 0.38 |
| snr_bin=<0 | 51 | 67 | 0.406 / 0.49 | 0.218 / 0.37 | 0.189 / 0.39 |
| snr_bin=>12 | 106 | 113 | 0.402 / 0.78 | 0.323 / 0.60 | 0.293 / 0.60 |
| polyphony=1 | 377 | 427 | 0.417 / 0.55 | 0.291 / 0.39 | 0.278 / 0.44 |
| polyphony=2 | 28 | 59 | 0.333 / 0.29 | 0.249 / 0.34 | 0.197 / 0.34 |
| overlap_type=none | 348 | 400 | 0.443 / 0.56 | 0.306 / 0.41 | 0.295 / 0.46 |
| overlap_type=same_class_only | 32 | 33 | 0.118 / 0.45 | 0.152 / 0.27 | 0.099 / 0.21 |
| overlap_type=time_freq | 9 | 19 | 0.203 / 0.26 | 0.244 / 0.42 | 0.202 / 0.47 |
| overlap_type=time_only | 16 | 34 | 0.273 / 0.24 | 0.135 / 0.21 | 0.092 / 0.18 |
| cross_taxon=False | 770 | 483 | 0.420 / 0.52 | 0.290 / 0.39 | 0.276 / 0.43 |
| cross_taxon=True | 3 | 3 | 0.007 / 0.00 | 0.127 / 0.00 | 0.080 / 0.00 |

### Empty windows with at least one detection (val thresholds)

| Model | test | test_region |
|---|---|---|
| Perch logits (ref.) | 0.31 | 0.70 |
| Baseline A | 0.65 | 0.98 |
| Baseline B | 0.67 | 0.92 |

### B − A, bootstrap over recordings

| Split | A cmAP [95% CI] | B cmAP [95% CI] | B − A [95% CI] | P(B > A) |
|---|---|---|---|---|
| test | 0.387 [0.358, 0.481] | 0.365 [0.336, 0.461] | -0.022 [-0.040, +0.001] | 0.04 |
| test_region | 0.289 [0.272, 0.397] | 0.274 [0.255, 0.380] | -0.015 [-0.038, +0.006] | 0.07 |

### Same classes as Perch logits (341 mappable species): cmAP

| Split | Perch logits | A | B |
|---|---|---|---|
| val | 0.515 | 0.460 | 0.463 |
| test | 0.581 | 0.398 | 0.374 |
| test_region | 0.418 | 0.289 | 0.274 |

### Run details

- Repo commit `e8cab67`; Perch ONNX SHA-256 `bf0c8467a924cb07…`; input: pam.common.perch_normalize (mean removed, peak 0.25), after mixing.
- Head: one-vs-rest logistic regression (L-BFGS, joint), standardised embeddings, positives up-weighted per class. L2 grid [0.1, 0.3, 1.0, 3.0], chosen on val cmAP: A = 0.1, B = 0.3.
- Baseline B: cost option (b): K=2 fixed epochs (epoch 0 and 1) of IENWindows(train, MixConfig(p_mix=0.5)), seed 1404. Mixed items: 37,182 of 74,288 (50%); labels per clip 0.93 → 1.47; clips with ≥ 2 species 11.1% → 45.3%.
- Excluded: 113 ien_bg windows (IENWindows uses source ien_a only; their audio was not shared).
