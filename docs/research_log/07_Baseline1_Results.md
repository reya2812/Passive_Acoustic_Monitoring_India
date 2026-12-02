# Baseline 1 results: frozen Perch 2.0 on original IEN Type A

Run Nov 13, 2026. Code: `src/b01_windows.py` → `b02_extract_perch.py` → `b03_name_map.py` → `b04_baseline1.py`. Raw numbers: `results/baseline1/metrics.json`, per-class tables `results/baseline1/*_per_class.csv`.

## Setup (one paragraph for the slide)
Team hand-off data (1,703 recordings, 55.1 h, 36,381 boxes; all files checked against SHA256SUMS), cut into **40,303 non-overlapping 5 s windows** (last window zero-padded). A class is present in a window if the window holds ≥ 1 s of the box (or ≥ half the box, for calls shorter than 2 s); smaller overlaps are ignored for that class, not counted as negatives. Perch 2.0 (official Kaggle v2, ONNX export, SHA-256 recorded) run once per window; embeddings and logits cached.
- **1a:** Perch's own classifier. IEN class score = Perch logit of the mapped label (341 of 362 species mapped: 306 exact, 26 GBIF synonyms, 9 checked by hand).
- **1b:** one-vs-rest logistic regression on the 1536-d embedding (standardised; positives up-weighted; L2 picked on val from {0.01, 0.1, 0.3, 1, 3}: 1.0). Species with ≥ 5 positive train windows: 261 classes.
- Thresholds: one per class, tuned on **val only** (max F1). Test = real audio only. `test_region` (Jharkhand, never seen) reported separately.

## Main table (test split)

| Metric (test) | 1a Perch logits | 1b LogReg on embeddings |
|---|---|---|
| Classes evaluated (≥ 1 test positive) | 77 | 67 |
| **Macro AP** (threshold-free, main metric) | **0.610** | 0.497 |
| Macro ROC-AUC | 0.970 | 0.944 |
| Macro F1 | 0.389 | 0.324 |
| Micro F1 | 0.286 | 0.265 |
| Micro precision / recall | 0.18 / 0.67 | 0.17 / 0.63 |
| Bird (Aves) macro AP · F1 | **0.642** · 0.405 (68 cl.) | 0.492 · 0.309 (57 cl.) |
| Frog (Amphibia) macro AP · F1 | 0.352 · 0.376 (3 cl.) | **0.481 · 0.402** (7 cl.) |
| Insect | not evaluable: no species-level insect labels | same |
| Mammal macro AP · F1 | 0.424 · 0.260 (5 cl.) | **0.630 · 0.411** (3 cl.) |
| Recall, **single-call** windows | 0.72 | 0.74 |
| Recall, **overlap** windows (≥ 2 species) | 0.61 | 0.51 |
| Empty windows with ≥ 1 false detection | 96% | 79% |
| Top-1 / Top-5, single-call windows | 0.49 / 0.55 | **0.78 / 0.91** |
| **Held-out state (Jharkhand), macro AP** | **0.415** | 0.402 |

Fair head-to-head on the **246 classes both can score** (test macro AP): **1a 0.597 vs 1b 0.506**. Birds 0.606 vs 0.492; frogs (3 classes) 0.352 vs 0.650; mammals 0.376 vs 0.630.

Template row for the team's Baseline 1 vs 2 table (test, micro F1 with val thresholds; per-taxon = macro F1):

| | Overall F1 | Bird F1 | Frog F1 | Insect F1 | Mammal F1 | Overlap-subset F1 | Single-call F1 |
|---|---|---|---|---|---|---|---|
| Baseline 1a | 0.286 | 0.405 | 0.376 | n/a | 0.260 | 0.451 | 0.335 |
| Baseline 1b | 0.265 | 0.309 | 0.402 | n/a | 0.411 | 0.325 | 0.354 |
| Baseline 2 | | | | | | | |

Overlap-subset F1 is higher than single-call F1 only because overlap windows contain more positives (precision is mechanically higher); **recall** is the honest overlap comparison (0.61 vs 0.72 for 1a, 0.51 vs 0.74 for 1b).

## What the numbers say
1. **Perch already ranks Indian birds well** (macro AUC 0.97, bird AP 0.64) with zero training. A linear head trained on our ~29k windows does *worse* on birds (0.49): for most bird species we have only a handful of training windows, whereas Perch's classifier saw thousands of examples per species.
2. **The head wins where Perch is weak or blind:** frogs (AP 0.35 → 0.48; 0.35 → 0.65 on shared classes), mammals, and top-1 identification on single-call windows (0.49 → 0.78). It also scores frog species Perch has no output for.
3. **Overlap hurts both, and the head more:** recall drops from single-call to overlap windows by 11 points for 1a and 23 points for 1b. This is the gap Baseline 2 (synthetic overlap mixtures) is meant to close.
4. **Generalisation to a new region is the weakest point:** macro AP falls to 0.42 (1a) / 0.40 (1b) on Jharkhand. 1b also drops from val 0.56 to test 0.50: new contributors/recorders.
5. **Thresholded scores are poor (precision ~0.18)** even though ranking is good: almost every empty window fires at least one of ~250 per-class thresholds. Part of this is real, part is missing labels (Type A is not exhaustively annotated).

## Problems found (for the failure-analysis slide)
| # | Problem | Evidence | Effect |
|---|---|---|---|
| P1 | **Perch label gap:** 21 IEN species (7,235 boxes) have no Perch output, mostly Western Ghats frogs (*Raorchestes* ×5 incl. *R. hassanensis*, 2,526 boxes) | name map | 1a cannot detect them at all |
| P2 | **No species-level insect labels** (insect boxes are genus/family/order: crickets, cicadas, backswimmers) | boxes.csv ranks | insect F1 cannot be computed at species level; frog and mammal averages rest on only 3–7 test classes |
| P3 | **Taxonomy drift** between IEN/GBIF and Perch (35 renames, e.g. *Turdoides* → *Argya*, *Accipiter badius* → *Tachyspiza badia*); 1 lump (*Carduelis caniceps* → *C. carduelis*) | name map | silent zero scores if not mapped |
| P4 | **Overlap recall drop** (1a −11 pts, 1b −23 pts) | subset recall | motivates Baseline 2 |
| P5 | **Region / contributor shift** (val → test → held-out state) | macro AP 0.56 → 0.50 → 0.40 (1b) | headline numbers overstate deployment |
| P6 | **Low precision at fixed thresholds**; 79–96% of empty windows get a false detection | empty-window rate | needs calibration / per-site thresholds; labels non-exhaustive so partly overestimated |
| P7 | **Few training windows per species** (261 of 362 species have ≥ 5) | train counts | linear head under-fits rare birds; Perch logits better there |
| P8 | **Frog split caveat:** two frog teams split by recording night, so same sites in train and test | team README | 1b frog numbers may be optimistic |

## Mitigations to propose (experiments, not claims)
| Problem | Proposed fix | Measured by |
|---|---|---|
| P4 overlap | **Baseline 2:** train the same head on + 2-/3-source synthetic mixtures of train calls and train noise | overlap-window recall, single-call recall must not drop |
| P1, P7 | **Combine 1a and 1b:** use Perch logits where a mapped label exists and the head elsewhere (or feed logits as features) | macro AP on shared + unmapped classes |
| P5 | Report per-region; site-level normalisation of embeddings; leave-one-state-out | test_region AP |
| P6 | Per-class calibration (Platt/isotonic on val); verify "false" positives by listening to a sample | precision at fixed recall; % of FPs that are real unlabelled calls |
| P2 | Evaluate insects at family/order level; ask annotators which insect groups matter | group-level AP |
| P8 | Rerun frog results with a contributor-pure split as a sensitivity check | frog AP change |

## Caveats
- One run; logistic regression is convex and deterministic, so seeds matter only for Baseline 2 mixtures.
- L2 grid: val macro-AP 0.475 (1e-4), 0.511 (1e-3), 0.537 (0.01), 0.546 (0.1), 0.551 (0.3), **0.556 (1.0)**, 0.544 (3.0); best is inside the grid. The first run (L2 0.1, test macro AP 0.484) is kept in `results/baseline1_grid_v1/`.
- Negatives include unlabelled calls, so all precision / F1 numbers are lower bounds; AP and AUC are less sensitive.
- Taxon averages for frogs and mammals rest on 3–7 test classes.
- **Threshold check (added 2026-11-13, after Baseline A/B):** a tie bug in the per-class threshold rule was found in the Baseline A/B run. I re-scored this baseline with the fixed rule (`src/b15_rescore_baseline1.py`, output in `results/baseline1_thresholds_v2/`, including `v1_vs_v2.csv`). 1a is unchanged. 1b moves by at most 0.02 on any threshold metric (test precision 0.168 → 0.166, recall 0.630 → 0.648, empty-window rate 0.787 → 0.788). The bug needs species with zero training windows, and 1b only covers species with at least 5. **Every number in this document stands, and P6 is a real effect, not a threshold artefact.**
