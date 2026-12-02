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
