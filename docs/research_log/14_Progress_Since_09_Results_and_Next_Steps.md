# PAM India: everything since doc 09, results and the way forward

*16 November 2026. Covers docs 10–13. Same data, splits, Perch ONNX file, features and metrics as docs 08–09 throughout. The team repo is untouched (read-only at commit e8cab67).*

---

## 1. Where doc 09 left us

Doc 09 ended with Baselines A and B done. Test cmAP:
- **A** (linear head on frozen Perch embeddings): 0.387.
- **B** (same head, trained with mixing): 0.365.
- **Perch's own classifier:** 0.581, which beat both.

It listed 13 problems. The main ones:
- incomplete labels (P1);
- overlap not fixed by mixing (P2);
- trained heads trailing Perch (P4);
- unseen species (P5);
- Perch's label gap for local frogs (P6);
- region shift (P7);
- poor calibration and false alarms (P8).

It then proposed a plan in two tiers:
- **5.1 quick wins:** fusion, calibration, seeds, mixing variants, listening checks.
- **5.2 core methods:** contributor-aware PU loss, taxonomy-aware outputs, multi-scale/set-prediction heads.

Since then:
- The two biggest quick wins were run.
- Then, at your request ("check once, then go fully in"), each core method got a cheap **go/no-go pilot** with a pass mark written down **before** it ran.
- The one pilot that passed was tested inside the full system.

Every choice was made on val. test and test_region were each evaluated once, and differences are paired bootstraps over recordings with 95% CIs.

---

## 2. Quick win 1: fusing Perch's classifier with our classifier (doc 10)

**What:**
- **Species both models know (321):** score = w · Perch logit + (1 − w) · our logit, with one w per taxon picked on val (birds 0.5, frogs 0.1, mammals 0.7).
- **Species only Perch knows (20):** Perch's score.
- **Species only our classifier knows (15, mostly Western Ghats frogs):** our score.

| test cmAP | A | Perch | **Fusion(A)** |
|---|---|---|---|
| all 362 species | 0.387 | 0.581 | **0.582** |
| Perch's 341 species | 0.398 | 0.581 | **0.607** |
| 11 species unseen in training | 0.004 | 0.608 (9 only) | **0.498** |
| frogs | 0.491 | 0.346 | **0.492** |

- **Fusion − A:** +0.195 [+0.126, +0.232] on test, +0.128 [+0.078, +0.168] on test_region.
- **Fusion − Perch, on Perch's species:** +0.026 [−0.008, +0.049], so not significant.
- **Stacking** (Perch logits as extra classifier inputs) was worse than fusion by 0.10.
- **Mixing still did nothing once fused:** Fusion(B) − Fusion(A) = +0.001.
- **The problem it created:** ranking species *within* a window got worse (top-1 0.718 → 0.458), because the three score sources have different scales.
- **A bug was found and fixed during the run:** Perch-only species were firing everywhere because of a wrong fallback threshold. The fixed rule thresholds each species by its score source; cmAP was unaffected.

**Answers:** P4 (we now match or beat Perch), P5 (9 of 11 unseen species detected), P6 (frogs kept).

## 3. Quick win 2: per-species calibration (doc 11)

**What:**
- **Hierarchical Platt scaling on val:** each species gets its own slope and offset, shrunk toward a shared prior for its score source.
- **λ (the strength of that shrinkage)** was chosen by recording-grouped cross-fitting.
- **Detection rule:** one global threshold, p ≥ 0.3, picked on val.

| test | A | Fusion (raw) | **Fusion + calibration, p ≥ 0.3** |
|---|---|---|---|
| top-1, single-species windows | 0.718 | 0.458 | **0.762** |
| precision | 0.245 | 0.458 | **0.755** |
| recall | 0.514 | **0.629** | 0.505 |
| micro-F1 | 0.332 | 0.530 | **0.605** |
| empty windows with any detection | 65% | 40% | **19%** |

- **Top-1, calibrated vs raw:** +0.30 [+0.18, +0.42].
- **test_region:** F1 0.174 (A) → 0.456; empty-window false alarms 98% → 26%.
- **The cost is recall** (0.63 → 0.51).
- **A bug was found and fixed during the run:** the Perch-only group collapsed to slope ≈ 0, which tied scores. A pooled prior, a slope floor and a check that cmAP doesn't change fixed it.

**Answers:** P8 (calibration and false alarms), and it undoes fusion's ranking damage.

---

## 4. Go/no-go pilots for the core methods (doc 12)

The pass marks were fixed on 15 November, before any pilot ran.

| Pilot | Method (plan 5.2) | Mark | Result | Verdict |
|---|---|---|---|---|
| 1 | Contributor-aware PU loss | beats naive loss on hidden-label simulation **and** on target-species cmAP, CI > 0; ordinary cmAP not down > 0.01 | sim +0.014 [+0.004, +0.032]; target +0.030 [+0.011, +0.048]; cmAP +0.021 | **PASS** (head alone) |
| 2 | Attention over Perch's 16 × 4 spatial grid (decides multi-scale / set prediction) | beats pooled head on 2-species **and** cross-taxon windows, CI > 0 | attention − pooled: 2-species −0.115, overall −0.065 (a post-hoc low-LR retry was also worse) | **FAIL** |
| 3 | Genus/family heads for unseen species | family median AP ≥ 0.30 | median 0.053 (Perch's own genus score: 0.70) | **FAIL** |

**What the failures tell us:**
- **Pilot 2.** A richer head on *frozen* Perch features cannot pull overlapping calls apart. The information has already been averaged away. Set prediction and multi-scale heads on frozen Perch are dropped. Fine-tuning Perch is the only route left for overlap (P2, P9).
- **Pilot 3.** Perch already knows most of the unseen species by name, so falling back to Perch in fusion (0.498) beats any taxonomy head. The 4 unseen species with no seen relative (two bats, a gecko, humans) cannot be helped by taxonomy at all.

## 5. PU loss inside the full system (doc 13)

Pilot 1's gain was for our classifier *alone*. In the full system it is mixed with Perch, so we tested whether the gain survives.
- **Decision rule, fixed before the run:** keep PU if the system gains ≥ +0.01 cmAP or target-species cmAP with CI > 0, and micro-F1 is not down by more than 0.01.
- **Method:** the PU head replaced head A, and fusion and calibration were re-run with unchanged code.

| test | doc 11 system (naive loss) | Same system, PU loss | PU − doc 11 [95% CI] |
|---|---|---|---|
| cmAP | **0.582** | 0.581 | −0.001 [−0.016, +0.013] |
| target-species cmAP | 0.797 | **0.808** | +0.010 [−0.001, +0.020] |
| micro-F1 (global threshold) | **0.605** | 0.488 | CI [−0.21, −0.06] |
| precision / recall | 0.755 / **0.505** | 0.748 / 0.362 | |
| top-1 | **0.762** | 0.640 | CI [−0.17, −0.07] |
| empty-window false alarms | 19% | **14%** | |

- **test_region:** cmAP 0.423 vs 0.417, target cmAP +0.012 (CI includes 0), F1 0.399 vs 0.456.
- **Verdict: STOP.** All three parts of the rule fail.
  - Perch's scores absorb PU's ranking gain.
  - The target-species gain (+0.010) is borderline, with the CI touching 0.
  - Detection and within-window ranking get clearly worse on test.
- **Val did not predict this.** On val, PU's F1 was slightly higher (0.754 vs 0.749). So the threshold picked on val doesn't carry over to test for the PU system.
- **Why it hurts:** PU stops penalising our classifier for scoring non-target species, so it scores them higher. In a single-species window these species then outrank the boxed one (top-1 down), and their calibrated scores shift between val and test.
- **Small, unproven upside:**
  - target-species cmAP is up about 0.01 on both test splits;
  - empty-window false alarms are lower (14% vs 19%; test_region 21% vs 26%).

  This hints that PU helps where the labels are complete, but only fully labelled audio can show that.

---

## 6. Scorecard: where each problem stands

| # | Problem (doc 09) | Status |
|---|---|---|
| P1 | Incomplete labels | PU helps the classifier alone but not the system. **Still open**; measuring it needs fully labelled audio |
| P2 | Overlap | **Not solvable on frozen Perch** (pilot 2). Needs fine-tuning |
| P3 | Wrong union labels from mixing | Not addressed. Mixing adds nothing even after fusion |
| P4 | Our classifier trails Perch | **Fixed by fusion** (0.582 vs 0.581; on Perch's species +0.026, n.s.) |
| P5 | Unseen species | **Mostly fixed by fusion** (9/11 detected, cmAP 0.498). Taxonomy failed |
| P6 | Perch's label gap (frogs) | **Fixed by fusion** (frogs 0.492 vs Perch 0.346) |
| P7 | Region shift | Improved (test_region cmAP 0.289 → 0.417, F1 0.174 → 0.456); not targeted directly |
| P8 | Calibration / false alarms | **Fixed by calibration** (precision 0.755, empty-window false alarms 19%) |
| P9 | Coarse frequency resolution | Same verdict as P2 |
| P10–P13 | Coverage, fragility, no precision test set, plan gaps | Open |

**Best system:** Fusion(A) + hierarchical calibration + p ≥ 0.3.

| | test cmAP | top-1 | micro-F1 | precision | empty-window false alarms |
|---|---|---|---|---|---|
| Baseline A | 0.387 | 0.718 | 0.332 | 0.245 | 65% |
| **Best system** | **0.582** | **0.762** | **0.605** | **0.755** | **19%** |

On test_region: cmAP 0.289 → 0.417, F1 0.174 → 0.456, empty-window false alarms 98% → 26%.

---

## 7. What to do next

**The honest picture.** The working system comes from combining and calibrating existing models, not from a new architecture. All three novelty methods fail on frozen Perch features. That is a solid finding with pre-registered evidence, but it means a further novelty result has to come from somewhere that changes the features or the evaluation.

In order of value:

1. **Freeze the current system as the project result.** Fusion(A) + calibration, with the full tables (by taxon, region, overlap slice). This is presentable now.
2. **Build a small fully labelled test set (plan 5.3).** Label every audible call in 1–2 h of held-out audio, chosen with the team's `rank-annotation` stage. It is the only way to:
   - measure true precision (P1, P12);
   - tell whether the "false alarms" are real calls;
   - give PU a fair test, since PU's extra detections may be right.

   This needs team time, not compute.
3. **Listen to a sample of the remaining false alarms** (plan 5.1). This is a cheap first estimate of how much of the measured false-alarm rate is really missing labels. About 2 hours of listening to 200 clips.
4. **Decide with the team and supervisor whether to fine-tune Perch.** It is the only remaining route to overlap (P2/P9), and also the only place mixing (doc 08) could start to help.
   - It needs a GPU and a trainable Perch checkpoint (TF/JAX). The ONNX export on this Mac can't be trained.
   - If yes, re-run pilots 1 and 2 under fine-tuning, with the same pass marks.
5. **Robustness of the current result (P11):** a second split seed and per-taxon CIs before any final claim. The Perch comparison rests on few species for mammals and frogs.
6. **Dropped (no more time):**
   - taxonomy heads;
   - set-prediction or attention heads on frozen Perch;
   - stacking;
   - PU in the current system;
   - mixing seeds/variants on frozen Perch (B never helped, even after fusion).

---

## 8. Files

| What | Where |
|---|---|
| Fusion | `10_Quick_Win1_Fusion_Results.md`, `src/b16_fusion.py`, `src/b17_stacking.py`, `results/fusion/`, `results/stacking/` |
| Calibration | `11_Quick_Win2_Calibration_Results.md`, `src/b18_calibration.py`, `results/calibration/` |
| Pilots | `12_Pilots_GoNoGo.md`; PU `src/b20_pu_pilot.py` → `results/pilot1_pu/`; spatial `src/b19_extract_spatial.py`, `src/b22_spatial_pilot.py` → `results/pilot2_spatial*/` (grid features in `data/team_baselines/spatial/`, 9 GB); taxonomy `src/b21_taxonomy_pilot.py` → `results/pilot3_taxonomy/` |
| PU in full system | `13_PU_In_Full_System.md`, `src/b23_pu_refit.py`, `src/b24_pu_system_compare.py` → `results/pu_base/`, `results/fusion_pu/`, `results/calibration_pu/`, `results/pu_system_compare/` |
| Kept failed runs | `results/fusion_th_v1/`, `results/stacking_th_v1/`, `results/calibration_v1_collapsed/` |
