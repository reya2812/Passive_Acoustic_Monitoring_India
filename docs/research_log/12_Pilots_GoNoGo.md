# Go/no-go pilots for the core methods

*Pass marks written 15 November 2026, **before** any pilot was run. Results are added below them and the marks are not edited.*

**Goal:** check cheaply whether each core method in plan 5.2 (doc 09) can work before investing weeks in it. Each pilot changes one thing on the same data, splits, features and metrics as docs 08–11. Choices are made on val; test and test_region are evaluated once.

## Pass marks (fixed in advance)

### Pilot 1: contributor-aware positive–unlabelled (PU) loss

Same linear classifier on the same cached Perch embeddings, L2 = 0.1 (Baseline A's value). Only the loss changes.

- **Target set.** A recording's target set is the species boxed anywhere in that recording.
- **Three losses compared:**
  - **naive:** every unboxed window is a negative (Baseline A);
  - **mask:** unboxed windows count as negatives only for target species and are ignored for the rest;
  - **PU:** target species keep their negatives; for every other species the windows are *unlabelled* and trained with a non-negative PU risk using prior π_j = c · (rate of species j in the recordings that target it), with c chosen on val.
- **Check (a), simulation.** In every training recording with 2+ boxed species, hide all boxes of one random species (seed 1404). This mimics a volunteer who did not target it. Train all three losses on the damaged labels and evaluate on the real test labels.
- **Check (b), real data.** Test cmAP counted only on each recording's target species, where the labels are nearly complete.

**PASS** if PU (or mask) beats naive on **both** checks, with a paired bootstrap 95% CI above 0:
- (a) on cmAP of the species whose labels were hidden;
- (b) on target-species test cmAP;
- and ordinary test cmAP no more than 0.01 lower.

### Pilot 2: spatial head, which decides multi-scale and set prediction

- **Input.** Perch's 16 (time) × 4 (frequency) × 1,536 spatial grid, the same ONNX file. Checked: the usual embedding equals the mean of this grid.
- **Head.** A small head that pools the grid with learned per-species attention instead of a plain average, trained on train, with its settings chosen on val.
- **Compared with:** the pooled-embedding linear head (Baseline A), and also inside the same fusion + calibration pipeline as doc 11.

**PASS** if the spatial head beats the pooled head on test cmAP for 2-species windows **and** cross-taxon windows, with a paired 95% CI above 0, and overall test cmAP is not lower.

**STRONG PASS** if, after fusion + calibration, it also beats doc 11's system on those slices.

**FAIL** means a richer head on frozen Perch cannot separate overlapping calls. Set prediction on frozen Perch would then be dropped; fine-tuning would become the only route.

### Pilot 3: taxonomy-aware output (genus/family) for unseen species

- **Heads.** Genus-level and family-level linear heads on the cached embeddings. A genus or family is "present" if any species of it is boxed, or if a genus/family-only box (no species given) of it is present.
- **Evaluated on** the 11 test species unseen in training. 7 have a family relative seen in training and 5 a genus relative; the other 4 (two bats, a gecko, humans) have none, so no taxonomy method can help them.
- **Metric.** For each unseen species, the AP of its genus (or family) score at finding the windows that contain it. Windows holding other members of that genus/family are excluded, so a model cannot score by detecting a sibling.

**PASS** if, on the unseen species with a seen family relative, family-level AP has median ≥ 0.30 **and** beats chance (prevalence) for at least 5 of 7. Genus level is reported the same way for the 5 with a genus relative. Perch's own genus/family scores are reported for comparison.

## Results

*(added after the runs)*

*Written 16 November 2026. All differences are paired bootstraps over recordings (500 resamples), shown as difference [95% CI].*

### Verdict at a glance

| Pilot | Method | Verdict |
|---|---|---|
| 1 | Contributor-aware PU loss | **PASS** (both checks, CI above 0; ordinary cmAP up, not down) |
| 2 | Spatial attention head (multi-scale / set prediction on frozen Perch) | **FAIL** |
| 3 | Genus/family heads for unseen species | **FAIL** |

### Pilot 1: PU loss: PASS

Code `src/b20_pu_pilot.py`, outputs `results/pilot1_pu/`. The naive loss is Baseline A exactly (test cmAP 0.387). In training, 99.5% of (window, species) pairs are unlabelled under the PU split and only 0.2% are target-of-recording negatives. The median within-recording rate q is 0.75.

**Check (b), real data (PU c = 0.3, picked on val target cmAP):**

| Test | naive | mask | PU | PU − naive |
|---|---|---|---|---|
| target-species cmAP (75 spp) | 0.687 | 0.693 | **0.716** | **+0.030 [+0.011, +0.048]** |
| ordinary cmAP | 0.387 | 0.259 | **0.408** | **+0.021 [+0.003, +0.041]** |
| test_region target cmAP | 0.661 | 0.617 | 0.666 | +0.005 [−0.014, +0.022] |
| test_region ordinary cmAP | 0.289 | 0.227 | 0.304 | +0.015 [−0.005, +0.039] |

**Check (a), simulation.** One species hidden per recording that has 2+ species: 373 recordings, 6,085 positives hidden (17.6% of train positives). PU c = 0.03 was picked on val.

| | naive (damaged labels) | mask | PU | PU − naive | naive with full labels |
|---|---|---|---|---|---|
| test, hidden-species cmAP (30 spp) | 0.344 | 0.274 | **0.358** | **+0.014 [+0.004, +0.032]** | 0.419 |
| test, ordinary cmAP | 0.351 | 0.241 | 0.357 | +0.007 [+0.001, +0.019] | |
| test_region, hidden-species cmAP (22 spp) | 0.261 | 0.241 | **0.300** | **+0.039 [+0.015, +0.063]** | 0.314 |
| test_region, ordinary cmAP | 0.258 | 0.242 | 0.276 | +0.018 [+0.004, +0.031] | |

**Against the mark:** (a) +0.014, CI above 0 ✔. (b) +0.030, CI above 0 ✔. Ordinary test cmAP +0.021, i.e. higher, not lower ✔. **PASS.** Masking fails badly on every count (ordinary cmAP −0.11 to −0.13): throwing away the unboxed negatives costs far more than the label noise in them.

**Caveats to carry into the full build:**
- **Gains are modest.** On test, PU recovers about a fifth of what hiding the labels cost (0.344 → 0.358 of 0.419). On test_region it recovers about three quarters (0.261 → 0.300 of 0.314).
- **The choice of c is not stable.** Val picked 0.3 on real labels and 0.03 on the simulation. On real labels, c = 0.3 also had the *lowest* val ordinary cmAP (0.437 vs naive 0.456), so val and test disagree on that metric.
- **Some fits stopped early.** Most PU fits hit the 500-iteration cap before converging, so the numbers are a lower bound on a tuned version.
- **Measured on the head alone.** These gains are for the linear head without Perch. Inside the fusion + calibration system (doc 11) part of them may be absorbed, because the head gets only 0.1–0.7 of the weight. This is the first thing to measure.

### Pilot 2: spatial attention head: FAIL

Code `src/b19_extract_spatial.py` and `src/b22_spatial_pilot.py`, outputs `results/pilot2_spatial/`. Grid cells are PCA-reduced to 256 dims. The pooled control is the same PCA features averaged, with the same training loop.

| Test cmAP | A | pooled (PCA) | attention | attention − pooled |
|---|---|---|---|---|
| overall | 0.387 | 0.372 | 0.307 | −0.065 [−0.110, −0.013] |
| 2-species windows | 0.327 | 0.315 | 0.200 | −0.115 [−0.168, −0.031] |
| cross-taxon windows | 0.307 | 0.327 | 0.222 | −0.105 [−0.208, +0.045] |

Val agreed: attention 0.397 vs pooled 0.407, and attention was worse on every overlap slice.

**Post-hoc check, added after seeing the result** (`results/pilot2_spatial_lowlr/`, LR 5e-4, L2 ∈ {1, 3}, 20 epochs). This was run to rule out bad optimisation; it does not change the verdict. Attention still trails on val (0.365 vs 0.388). On test, attention − pooled is −0.034 [−0.077, +0.009] overall and −0.067 [−0.128, +0.004] on 2-species windows. test_region shows small mixed signs with CIs including 0.

Since the PASS mark was not met, the STRONG PASS (fusion + calibration) step was not run. **Conclusion as fixed in advance:** a richer head on frozen Perch does not separate overlapping calls, so set prediction and multi-scale heads on frozen Perch are dropped. Fine-tuning Perch (or a trainable front end) is the only route left for overlap.

### Pilot 3: taxonomy heads: FAIL

Code `src/b21_taxonomy_pilot.py`, outputs `results/pilot3_taxonomy/`. There are 211 genus heads and 93 family heads.

- **Family level (7 unseen test species with a seen family relative):** median AP **0.053** (mark ≥ 0.30) ✘. It beats chance 7/7 and beats 2× chance 6/7 ✔.
- **Genus level (5 species):** median AP 0.048, against **0.70 for Perch's own genus score** (max Perch logit over the genus).
- **Where it works:** *Oriolus xanthornus*, genus AP 0.58 (Perch genus 0.51), and *Hirundo rustica*, 0.45. These are species whose relatives are common in training.
- **Where it does not:** *Otus lettia* 0.007 and *Tringa ochropus* 0.048, where Perch scores 0.75 and 0.70.

**Conclusion:** taxonomy heads on frozen embeddings are far above chance but far below the mark, and Perch already knows most of these species by name. The four with no seen relative (two bats, a gecko, humans) cannot be helped by any taxonomy method. **Unseen species are better served by the fusion fallback to Perch (doc 10: unseen cmAP 0.498) than by taxonomy heads.** Drop this method.

### Recommendation

1. **Go fully in on the PU loss.** It is the one core method that passed.
   - First, plug the PU head into the doc 10–11 pipeline in place of Baseline A's head, and re-measure test cmAP, the target-species cmAP and calibrated F1 against doc 11's system.
   - Then fix the open issues: a convergence budget, a c grid chosen on a combined val metric, and per-taxon c.
2. **Drop** taxonomy heads and set prediction / spatial heads on frozen Perch. Unseen species stay with the Perch fallback in fusion.
3. **Overlap needs fine-tuning.** If the team wants to keep overlap as a goal, the next decision is whether to fine-tune Perch's last blocks (not possible in ONNX on this Mac, so it needs the team's GPU or a TF/JAX checkpoint). That decision is for the team; nothing in pilots 1–3 depends on it.
