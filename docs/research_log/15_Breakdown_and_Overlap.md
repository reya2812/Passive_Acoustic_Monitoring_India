# Where the system works and fails, and how much same-species overlap there is

*16 November 2026. This covers meeting points 2 (family-wise and class-wise metrics), 3 (overlap between calls of the same species) and 4 (cleaner tables).*

**Setup.**
- **System.** The final system from doc 11: Fusion(A) + hierarchical Platt + global threshold p ≥ 0.3.
- **Nothing retrained.** Every number comes from saved scores. The script checks that it reproduces doc 11 (test cmAP 0.582, micro-F1 0.611 over the informative species).
- **Metrics.**
  - **AP** measures ranking and needs no threshold.
  - **P / R / F1** are taken at the threshold p ≥ 0.3. They count only species that can fire at all, meaning species seen in training or with a Perch class.
  - **CIs** are a 95% bootstrap over recordings (500 resamples, seed 1404).
- **Full tables.** All tables, including every species, are in `results/breakdown/tables.md`.

## Key findings

1. **The biggest problem is the threshold, not the ranking.** On test, 68% of missed calls (686 of 1,007) belong to species the system ranks well (AP ≥ 0.7). Eighteen species have AP ≥ 0.7 but recall below 0.3, and 14 of them are never detected at all. This is a calibration problem, so it is meeting point 1.
2. **Mammals are not worse than Perch.** The low mammal macro AP (0.36) comes from the two bats, which have no signal (AP 0.005). On the 5 mammal species Perch can score, the system gets 0.50 against Perch's 0.41. The Nov 16 deck's open problem "mammals 0.36 vs 0.41" compared different species sets and should be corrected.
3. **Frogs are where fusion helps most.** On the 3 frog species Perch knows, the system scores 0.65 against Perch's 0.35. Frogs also have the worst precision of any taxon (0.49).
4. **Per-species numbers are fragile.** Of the 83 species with test positives, 49 appear in only one test recording, and 23 have fewer than 5 positive windows. A species-level AP is often really the result for a single recording.
5. **More training data does not mean better species.** AP and the number of training windows are barely related (Spearman ρ 0.07 on test). *Raorchestes jayarami* has 2,183 training windows and a test AP of 0.07, from a single test recording.
6. **Two calls of the same species at once barely appear in the labels.**
   - The raw box table seemed to show many such cases. I reported 6,032 pairs last turn, but most of those were frog pulses that only touch.
   - Using the team's 0.05 s rule, 566 pairs overlap.
   - In test and test_region, 84 (window, species) pairs show same-species overlap. In 83 of them, a long "bout" box is drawn around the individual call boxes. Only one is two separate calls really overlapping (figure below).
   - The current labels therefore cannot test whether a model can separate two animals of the same species.
7. **Overlap between different species, time only, is a real weak spot.** Recall is 0.29 on these test windows, against 0.52 on windows with no overlap.

## 1. By taxon

| test | species | windows | macro AP [95% CI] | Perch alone | head A alone | P | R | F1 |
|---|---|---|---|---|---|---|---|---|
| Birds | 68 | 1,503 | 0.621 [0.57, 0.71] | 0.610 | 0.444 | 0.87 | 0.49 | 0.62 |
| Frogs | 7 | 379 | 0.492 [0.43, 0.74] | 0.346 (3 spp) | 0.491 | 0.49 | 0.44 | 0.47 |
| Mammals | 7 | 211 | 0.358 [0.21, 0.45] | 0.414 (5 spp) | 0.402 | 0.92 | 0.88 | 0.90 |
| Mammals, same 5 spp as Perch | 5 | 182 | **0.499** | 0.414 | | | | |

| test_region | species | windows | macro AP [95% CI] | Perch alone | head A alone | P | R | F1 |
|---|---|---|---|---|---|---|---|---|
| Birds (only taxon present) | 47 | 486 | 0.417 [0.39, 0.53] | 0.418 | 0.347 | 0.61 | 0.37 | 0.46 |

"Perch alone" only covers species Perch has, so compare like with like. On matched species sets the system is ahead or level everywhere:
- birds 0.621 vs 0.610;
- frogs 0.65 vs 0.35;
- mammals 0.50 vs 0.41;
- test_region birds 0.417 vs 0.418.

## 2. By family (test, families with ≥ 10 test windows)

| family | taxon | spp | windows | macro AP [95% CI] | Perch | head A | P | R | F1 |
|---|---|---|---|---|---|---|---|---|---|
| Rhacophoridae (bush frogs) | Frogs | 7 | 379 | 0.492 [0.43, 0.74] | 0.346 | 0.491 | 0.49 | 0.44 | 0.47 |
| Corvidae (crows, treepies) | Birds | 3 | 297 | 0.568 [0.46, 0.71] | 0.617 | 0.421 | 0.71 | 0.58 | 0.64 |
| Caprimulgidae (nightjars) | Birds | 1 | 188 | **0.993** [0.98, 1.00] | 0.992 | 0.981 | 0.99 | 0.94 | 0.96 |
| Cisticolidae (tailorbird, prinias) | Birds | 3 | 173 | 0.710 [0.62, 0.89] | 0.750 | 0.483 | 0.89 | 0.44 | 0.59 |
| Sciuridae (squirrels) | Mammals | 2 | 167 | **0.979** [0.52, 1.00] | 0.873 | 0.577 | 0.92 | 0.95 | 0.94 |
| Phasianidae (junglefowl, partridges) | Birds | 5 | 125 | 0.613 [0.34, 0.99] | 0.595 | 0.349 | 0.98 | 0.66 | 0.79 |
| Sturnidae (mynas) | Birds | 2 | 72 | 0.769 [0.15, 0.93] | 0.697 | 0.526 | – | **0.00** | 0.00 |
| Pycnonotidae (bulbuls) | Birds | 2 | 65 | 0.476 [0.36, 0.80] | 0.541 | 0.131 | 1.00 | 0.06 | 0.12 |
| Upupidae (hoopoe) | Birds | 1 | 56 | **0.990** [0.99, 1.00] | 0.985 | 0.983 | 1.00 | 0.98 | 0.99 |
| Megalaimidae (barbets) | Birds | 3 | 51 | 0.489 [0.34, 0.99] | 0.491 | 0.345 | 0.92 | 0.71 | 0.80 |
| Rallidae (waterhen) | Birds | 1 | 50 | 0.912 [0.88, 0.96] | 0.906 | 0.880 | 0.97 | 0.70 | 0.81 |
| Hirundinidae (swallows) | Birds | 2 | 47 | 0.812 [0.70, 1.00] | 0.542 | 0.919 | 0.79 | 0.49 | 0.61 |
| Cuculidae (cuckoos, koel) | Birds | 4 | 36 | 0.718 [0.38, 0.92] | 0.719 | 0.592 | 0.68 | 0.36 | 0.47 |
| Muscicapidae (flycatchers, robins) | Birds | 3 | 36 | 0.507 [0.05, 0.85] | 0.560 | 0.218 | 0.50 | 0.11 | 0.18 |
| Laniidae (shrike) | Birds | 1 | 31 | 0.791 [0.78, 0.81] | 0.752 | 0.780 | 1.00 | 0.26 | 0.41 |
| Strigidae (owls) | Birds | 5 | 31 | 0.733 [0.56, 0.94] | 0.651 | 0.645 | 0.83 | 0.16 | 0.27 |
| Picidae (woodpeckers) | Birds | 2 | 29 | 0.682 [0.34, 0.97] | 0.786 | 0.118 | 1.00 | 0.10 | 0.19 |
| Nectariniidae (sunbirds) | Birds | 3 | 28 | **0.136** [0.03, 0.50] | 0.152 | 0.109 | – | 0.00 | 0.00 |
| Emballonuridae + Molossidae (bats) | Mammals | 2 | 29 | **0.005** | – | – | – | – | – |

The test_region family table is in `tables.md`. The weakest families there are bulbuls (0.11), leaf warblers (0.08) and orioles (0.32).

**Three kinds of failure show up in these tables:**

- **(a) Ranked well, never fires.** The species is ranked well but sits below the global threshold. Examples: mynas, long-tailed tit, owls, woodpeckers and the shrike, with AP 0.7–0.9 but recall 0–0.26. The fix is per-species or context-aware thresholding (point 1).
- **(b) Ranked badly.** Sunbirds (0.14), *Merops* (0.05) and the test_region bulbuls and leaf warblers (≤ 0.11). Neither Perch nor head A separates these from other species, so a threshold cannot help.
- **(c) No signal.** The two bats have no Perch class and no training windows, and humans score AP 0.04. No head can learn them; they need new data or a different input (bats call partly above 16 kHz).

**A note on the CIs.** Many families rest on 1–3 recordings. When a resample drops a recording, its species can disappear from the average. So some CIs are lopsided, or sit mostly above the point value (e.g. Rhacophoridae 0.49 [0.43, 0.74]). Read family CIs as "how much this depends on which recordings we happen to have", not as precise error bars.

## 3. Species level

| | test | test_region |
|---|---|---|
| Species with positives | 83 | 47 |
| AP ≥ 0.8 / 0.5–0.8 / 0.2–0.5 / ≤ 0.2 | 30 / 19 / 15 / 19 | 8 / 14 / 6 / 19 |
| Species in only one test recording | 49 | 20 |
| Species with < 5 positive windows | 23 | 26 |
| System better than Perch by > 0.02 / worse by > 0.02 (of those Perch has) | 27 / 14 (of 77) | 10 / 9 (of 47) |
| Ranked well (AP ≥ 0.7) but recall < 0.3 | 18 | 4 |
| Share of all missed calls that are in AP ≥ 0.7 species | 68% (686 / 1,007) | 36% (109 / 305) |

**Ranked well but under the threshold (test, ≥ 10 windows):**

| species | windows | recordings | AP | recall |
|---|---|---|---|---|
| *Acridotheres tristis* (common myna) | 59 | 5 | 0.750 | 0.00 |
| *Dendrocitta vagabunda* (rufous treepie) | 38 | 4 | 0.702 | 0.24 |
| *Lanius schach* (long-tailed shrike) | 31 | 1 | 0.791 | 0.26 |
| *Hirundo rustica* (barn swallow) | 20 | 1 | 0.748 | 0.00 |
| *Picus chlorolophus* (lesser yellownape) | 19 | 1 | 0.753 | 0.00 |
| *Arborophila torqueola* (hill partridge) | 19 | 1 | 0.964 | 0.00 |
| *Aegithalos concinnus* (black-throated tit) | 16 | 1 | 0.885 | 0.00 |
| *Culicicapa ceylonensis* (grey-headed canary-flycatcher) | 16 | 1 | 0.810 | 0.00 |
| *Gracupica contra* (pied myna) | 13 | 2 | 0.789 | 0.00 |
| *Saxicola caprata* (pied bushchat) | 13 | 1 | 0.829 | 0.00 |
| *Glaucidium radiatum* (jungle owlet) | 13 | 3 | 0.767 | 0.15 |
| *Otus lettia* (collared scops owl) | 10 | 1 | 0.912 | 0.00 |
| *Pteruthius aeralatus* (shrike-babbler) | 10 | 1 | 1.000 | 0.20 |

The largest single source of missed calls is the frog *Raorchestes luteolus*: AP 0.99 but recall 0.36, across 227 windows.

## 4. Same-species overlap (meeting point 3)

**Method.** For each labelled species in each window, its boxes are put in one group:
- one call;
- repeated calls that never overlap;
- overlapping in time;
- overlapping in time and frequency;
- overlapping in time with the frequency band unknown. This last group is mostly frogs, because only 37% of frog boxes have frequency bounds.

Overlap uses the team's rule (> 0.05 s), and each group is also checked for nested boxes.

| split | group | pairs | species | recall | mean p | true species ranked 1st |
|---|---|---|---|---|---|---|
| test | one call | 1,295 | 77 | 0.49 | 0.42 | 0.51 |
| test | repeated, no overlap | 719 | 50 | 0.53 | 0.45 | 0.67 |
| test | overlap in time and frequency | 26 | 4 | 0.89 | 0.71 | 0.85 |
| test | overlap in time, band unknown | 24 | 1 | 0.71 | 0.31 | 1.00 |
| test | overlap in time only | 1 | 1 | 1.00 | 0.89 | 1.00 |
| test_region | one call | 303 | 41 | 0.34 | 0.28 | 0.47 |
| test_region | repeated, no overlap | 150 | 25 | 0.48 | 0.41 | 0.57 |
| test_region | overlap in time and frequency | 33 | 12 | 0.18 | 0.15 | 0.36 |

**Most of these overlaps are nested boxes, not two animals.**

| split | same-species overlap pairs | bout box with call boxes inside | other overlap (possibly two animals) |
|---|---|---|---|
| train | 730 | 511 | 219 (212 birds) |
| val | 46 | 34 | 12 |
| test | 51 | 50 | **1** |
| test_region | 33 | 33 | **0** |

![Overlap examples](results/overlap/figs/overlap_examples.png)

*The examples are picked by rule from `pairs.csv`, not by hand.*
- **Squirrels (rows 1–2):** several boxes cover the whole window, with per-call boxes inside them.
- **Frog (row 5):** one long box with 15 pulse boxes inside.
- **test_region miss (row 4):** a faint, partly clipped call at the window edge.
- **Different-species example (row 6):** a loud broadband sound in the first second, and all three faint calls missed.

**What this means for DETR / set prediction:**
1. **Our test sets cannot measure separating two animals of the same species.** There is one genuine case in test and none in test_region. Training has at most 219, mostly birds, and these still need checking by ear.
2. **A presence score cannot count calls.** Within each species, the calibrated probability barely rises with the number of calls in the window. The median Spearman ρ is 0.09 on test (20 species) and 0.24 on test_region (7 species).
3. **Before any DETR work, the team needs an evaluation set** with one box per call and the bout boxes removed or marked. This could be a cleaned subset, a few hours of new labels, or synthetic same-species mixtures (with the same caveat as Baseline B: test on real audio).

**Window level, by the team's overlap type between different species** (informative species, threshold p ≥ 0.3):

| split | overlap type | windows | P | R | F1 |
|---|---|---|---|---|---|
| test | none | 1,287 | 0.88 | 0.52 | 0.66 |
| test | same species only | 41 | 0.87 | 0.78 | 0.82 |
| test | time only | 83 | 0.88 | **0.29** | 0.43 |
| test | time + frequency | 285 | 0.93 | 0.54 | 0.68 |
| test_region | none | 348 | 0.91 | 0.41 | 0.57 |
| test_region | same species only | 32 | 0.75 | 0.18 | 0.29 |
| test_region | time only | 16 | 1.00 | **0.15** | 0.26 |
| test_region | time + frequency | 9 | 0.86 | 0.32 | 0.46 |

- **Time-only overlap** (different species calling at the same moment in separate bands) has the lowest recall on both splits.
- **Time + frequency overlap** is surprisingly not worse than no overlap on test.
  - 163 of these 285 windows are birds with squirrels. The squirrel boxes span about 2–16 kHz, so they "overlap" any bird call.
  - Squirrels are detected 95% of the time, which lifts the whole group.
  - So on this test set, the team's time_freq tag mostly marks squirrel windows rather than hard overlaps.

## 5. What this changes for the plan

| Meeting point | What the breakdown says | Next |
|---|---|---|
| 1. Learnable / context calibration | 68% of test misses are in well-ranked species. A single global p leaves 18 species almost undetected. | Do this first. Compare per-species thresholds (with shrinkage), taxon/context-dependent Platt, and the current global p. Pick on val, use the paired bootstrap on test, and set the pass mark before running. |
| 3. Same-species overlap / DETR | Cannot be measured with the current test labels (1 genuine case). | Build a clean call-level evaluation subset before any DETR experiment. Listen to the 219 training candidates. |
| 5. Context-aware modelling | Time-only cross-species overlap has recall 0.15–0.29. The loud-onset example suggests context or noise matters. | Use as a later pilot. The feature to test is the window's neighbours and co-occurring species. |
| 6. FFT / spectrogram input | Bats score ≈ 0 because they have no Perch class and call partly above 16 kHz. | Bats need different input and sample-rate handling, not a new head. Flag to the team as a data/scope question. |
| Nov 16 deck | "Mammals below Perch" was a species-set mismatch. | Corrected on 17 November: the deck now says "Bats get no signal; mammals Perch knows: 0.50 vs its 0.41". |

## Files

- **Scripts:**
  - `src/b25_breakdown.py`: species, family and taxon metrics with bootstrap CIs.
  - `src/b26_overlap_same_species.py`: overlap groups, nested-box check, count signal, window-level overlap types.
  - `src/b27_overlap_figures.py`: spectrogram examples.
  - `src/b28_tables.py`: markdown tables.
- **Results:**
  - `results/breakdown/`: `per_species.csv`, `per_family.csv`, `per_taxon.csv`, `metrics.json`, `tables.md`.
  - `results/overlap/`: `pairs.csv`, `by_group*.csv`, `by_simultaneous_calls.csv`, `by_window_overlap_type.csv`, `metrics.json`, `figs/overlap_examples.png`.

---

## Update, 18 November 2026: tables re-run on the current system (LF-1 + calibration)

The tables above use the doc 11 system (searched fusion weights). Doc 17 replaced it with the learned fusion LF-1. The same scripts (b25 → b28) were re-run unchanged on `results/calibration_lf1`. The new tables are in **`results/breakdown_lf1/tables.md`**. Overall numbers match doc 17 exactly: test cmAP 0.583, P 0.780, R 0.554, F1 0.647; test_region 0.422 / F1 0.447.

| test | doc 11 system (above) | **LF-1 system (current)** |
|---|---|---|
| Birds: macro AP / P / R / F1 | 0.621 / 0.87 / 0.49 / 0.62 | **0.626** / 0.89 / 0.46 / 0.61 |
| Frogs: macro AP / P / R / F1 | 0.492 / 0.49 / 0.44 / 0.47 | **0.497 / 0.61 / 0.76 / 0.68** |
| Mammals: macro AP / P / R / F1 | **0.358** / 0.92 / 0.88 / 0.90 | 0.315 / 0.93 / 0.87 / 0.90 |
| Mammals, the 5 species Perch knows: system vs Perch | 0.499 vs 0.414 | 0.439 vs 0.414 |
| Frogs, the 3 species Perch knows: system vs Perch | 0.647 vs 0.346 | 0.658 vs 0.346 |
| Missed calls (FN) | 1,007 | **922** |
| …of which in species with AP ≥ 0.7 | 686 (68%) | 583 (63%) |
| Ranked well (AP ≥ 0.7) but recall < 0.3 | 18 species (14 never detected) | 16 species (13 never detected) |
| test_region birds: macro AP / F1 | 0.417 / 0.46 | 0.422 / 0.45 |

**What changed:**
- **Frogs gain the most** at the threshold: F1 0.47 → 0.68, with recall up from 0.44 to 0.76.
- **Mammals lose some ranking quality** (0.358 → 0.315). The learned fusion trusts Perch only for mammals (doc 17).
- **The main finding still holds:** most misses are threshold misses in well-ranked species (63%, down from 68%).

Family tables are in the new `tables.md`. Same-species overlap results do not depend on the system and are unchanged.
