# Quick win 1: combining Perch's classifier with our trained classifier (fusion)

*Run 15 November 2026. This is the first step of plan 5.1 in doc 09. It fixes problems 4, 5 and 6: our trained classifiers trail Perch's own, they miss species unseen in training, and Perch has no label for 21 IEN species. Same data, splits, features, saved classifiers and metrics as doc 08. Nothing was refitted for fusion, and every weight was chosen on val only.*

## 1. What we did

We tried two ways of combining Perch's own scores with the Baseline A classifier.

**Late fusion (`src/b16_fusion.py`), the main method.** For each species, the score depends on which models can score it:

| Species group | Count | Score |
|---|---|---|
| Perch has a label **and** the species is in training | 321 | `w · Perch logit + (1 − w) · our logit` |
| Perch has a label, species **not** in training | 20 | Perch logit (our classifier gives a constant there) |
| No Perch label, species in training | 15 | our logit (mostly Western Ghats frogs) |
| Neither | 6 | cannot be detected |

- **Weight `w`:** searched over 0, 0.1, …, 1 on **val cmAP**. We tried one weight for everything and one weight per taxon, each with raw logits and with per-species z-scores.
- **Chosen on val:** raw logits with per-taxon weights. Birds w = 0.5, frogs w = 0.1 (mostly our classifier), mammals w = 0.7.
- **Test use:** test and test_region were evaluated once, after the choice was made.
- **Also run:** the same fusion with Baseline B's classifier.

**Stacking (`src/b17_stacking.py`), the alternative.** We refitted the classifier on Perch's 1,536-d embedding plus Perch's 338 logits for the mapped labels. It used the same solver, L2 grid and val selection as A; L2 = 0.3 was chosen.

## 2. Results

**cmAP, mean over species (bold = best; 95% bootstrap CI over recordings, paired):**

| | Baseline A | Baseline B | Perch's classifier* | **Fusion (A)** | Fusion (B) | Stacking |
|---|---|---|---|---|---|---|
| val | 0.456 | 0.457 | 0.515 | 0.541 | **0.551** | 0.480 |
| **test** | 0.387 | 0.365 | 0.581 | **0.582** | **0.583** | 0.478 |
| test_region | 0.289 | 0.274 | **0.418** | 0.417 | **0.420** | 0.340 |
| test, Perch's 341 species only | 0.398 | 0.374 | 0.581 | **0.607** | **0.609** | 0.496 |
| test, 11 species unseen in training | 0.004 | 0.008 | 0.608 (9 only) | **0.498** | **0.502** | 0.498 |

*\*Perch scores only the 341 species it has a label for.*

**Paired differences on test** (95% CI):

| Comparison | test | test_region |
|---|---|---|
| Fusion − Baseline A (all 362 species) | **+0.195 [+0.126, +0.232]** | **+0.128 [+0.078, +0.168]** |
| Fusion − Perch's classifier (on Perch's 341) | +0.026 [−0.008, +0.049], P(>0) = 0.92 | −0.001 [−0.022, +0.028] |
| Fusion(B) − Fusion(A) | +0.001 [−0.006, +0.015] | +0.003 [−0.010, +0.017] |
| Stacking − Fusion | −0.104 [−0.125, −0.067] | −0.077 [−0.106, −0.033] |

**By taxon (test cmAP):**

| | A | Perch's classifier | Fusion (A) |
|---|---|---|---|
| Birds (68 species) | 0.399 | 0.610 | **0.621** |
| Frogs (7; Perch scores 3) | 0.491 | 0.346 | **0.492** |
| Mammals (7; Perch scores 5) | 0.232 | **0.414** | 0.358 |

**Detection at val-tuned thresholds (test):**

| | A | Perch's classifier | Fusion (A) |
|---|---|---|---|
| precision | 0.245 | **0.505** | 0.458 |
| recall | 0.514 | 0.606 | **0.629** |
| micro-F1 | 0.332 | **0.551** | 0.530 |
| empty windows with any detection | 0.645 | **0.313** | 0.396 |
| test_region precision | 0.112 | 0.240 | **0.294** |
| test_region empty windows with any detection | 0.981 | 0.701 | **0.592** |
| top-1 on single-species windows | **0.718** | 0.480 | 0.458 |

## 3. What this means

1. **Fusion is far better than our trained classifier.** It adds +0.195 test cmAP over A and +0.128 on the held-out region, and both CIs are well above 0. It is now the system to beat.
2. **Fusion matches Perch's classifier and covers more species.**
   - On Perch's own 341 species it is +0.026 on test, but the CI includes 0 (P = 0.92), and on test_region it is level.
   - It also scores the 21 species Perch has no label for. It keeps our classifier's frog advantage (0.49 vs 0.35, and on 7 frog species instead of 3) and detects 9 of the 11 unseen species.
   - Plan target ("above 0.581 and 0.387 on all classes; unseen > 0"): **met for A and for unseen species. Against Perch the result is numerically above but not significant.**
3. **The species neither model has seen stay at about 0:** 2 test species and 6 overall. Only the taxonomy and open-set methods (5.2) can help them.
4. **Mixing still makes no difference** once fused: Fusion(B) − Fusion(A) = +0.001 [−0.006, +0.015]. This agrees with doc 08.
5. **Late fusion beats stacking by 0.10.** With only a few examples per species, the refitted classifier cannot learn how far to trust Perch's logits. A fixed weight per taxon does that better.
6. **Fusion fixed the false alarms on the region shift but broke ranking across species.**
   - On test_region, empty windows with a detection fell from 98% to 59%, and precision rose from 0.11 to 0.29.
   - Top-1 and sample-mAP (ranking species *within* a window) fell, because the three species groups produce scores on different scales.
   - **This is exactly what per-species calibration (the next quick win) is meant to fix.**
7. **Mammals got worse than Perch's classifier (0.358 vs 0.414).** Their weight (0.7) was chosen on val, where our classifier is strong on mammals (0.85 val); on test it is weak there. Calibration and more seeds should tell us whether this is noise from only 7 species.

## 4. Caveats

- **A threshold bug was found and fixed during this run** (cmAP unaffected). The first evaluation used one fallback threshold for all classes. Perch-only species then fired on almost every window: 90% of empty test windows had a detection, and *Otus lettia* alone had 1,312 false alarms. The fixed rule thresholds each species by where its score comes from:
  - Perch-only species: Perch's own thresholds, unchanged from the Perch baseline.
  - Fused species: val max-F1, falling back to the median fused threshold.
  - Our-classifier-only species: val max-F1, falling back to 0.

  The bug was spotted in the test false-alarm counts, but it was just as visible on val (87% of empty windows), and the fix is a fixed rule with nothing tuned on test. The pre-fix outputs are kept in `results/fusion_th_v1/` and `results/stacking_th_v1/`.
- **Val is optimistic for fusion.** The weights were chosen on val, so val gains (+0.085 over A; +0.048 over Perch on its 341 species) are larger than on test (+0.026).
- **The comparison with Perch is fragile.** Mammals, frogs and the unseen group each rest on 2–11 test species, and there is one split seed.
- **Problem 1 still applies.** Incomplete labels mean precision and false alarms are still over-counted for every model.

## 5. Next

- **Per-species calibration (Platt on val), applied to the fused scores.** Its goals:
  - put the three score groups on one probability scale, which should restore within-window ranking (top-1);
  - improve precision at a fixed recall.

  This is the next quick win.
- Then the extra mixing seeds (1405, 1406) and the mixing-label variants. Fusion(B) should be re-checked once those exist.

## 6. Files

- **Code:**
  - `src/b16_fusion.py`: late fusion, weight search, `source_thresholds`.
  - `src/b17_stacking.py`: stacking; `--eval-only` reuses the saved classifier.
- **Results:**
  - `results/fusion/`: metrics.json (incl. the full val search curves), per_species.csv, scores.npz, run.log.
  - `results/stacking/`: the same, plus head.npz.
- **Unchanged inputs:** `results/team_baselines/heads.npz` and the cached Perch features (checked to match b12 before use).
