# 57. Why does human call timing help so much more than detector timing? (plan and rules, fixed before any result)

Written 29 Nov, about 05:15, after doc 56 and before any run in this doc.

## The question

| Call timing from | Detector test recall | L1 test cmAP − NONE |
|---|---|---|
| Human boxes | 1.00 | +0.063 |
| Human boxes, 30–50% kept at random (WP7) | 0.30–0.50 | +0.013 to +0.027 |
| Automatic detectors (6 tried) | 0.24–0.45 | about −0.004 to +0.007 |

So at the same recall, our detectors give less than random human boxes. There are three suspects, which are not exclusive:
- **(a) Wrong calls:** detectors find the calls that add little beyond whole-clip Perch, and miss the ones that add a lot.
- **(b) Boundaries:** detector intervals are looser, so the V5 view (call kept, the rest 20 dB down) is less clean.
- **(c) False alarms:** junk crops add noise.

And one model-side question:
- **(d)** Can a head *trained* on Perch embeddings of call crops do better than frozen Perch on the same crops?

Unchanged: splits, the Perch ONNX, stored audio, NONE, the b47 learned fit (λ on val), and bootstrap over recordings (500, seed 1404). Test is used only for the final numbers.

---

## Tests 1 and 2: decomposing the gap (`src/b77_gain_decomp.py`)

**Inputs:** per-box V5 Perch logits already on disk (doc 48 WP7 job):
- human timing boxes: `results/plan48/boxes_human`;
- original CRNN boxes (doc 45 detector): `results/plan48/boxes_crnn`.
- Repeated for **UNION-F1** boxes (the final model's detector) once their per-box scores exist (test 3 job).

**Matching (per window, window-relative times):**
- a human box is **found** if some detector interval has time-IoU ≥ 0.3 with it, otherwise **missed**;
- a detector interval is a **true positive (TP)** if it has time-IoU ≥ 0.3 with some human box, otherwise a **false alarm**.

**Call sets.** Each set is turned into per-window max/mean per-call logits (no call → whole-clip Perch), then the L1 fit, then test/Jharkhand/val cmAP:

| Set | What |
|---|---|
| H_all | all human boxes |
| H_found | human boxes the detector found |
| H_missed | human boxes the detector missed |
| R_found (5 seeds) | random human boxes, each kept with probability = the found fraction |
| R_missed (5 seeds) | same, with the missed fraction |
| D_tp | detector TP intervals only |
| D_all | all detector intervals (= the real system's L1) |

**Test 1, "which calls" (suspect a).** The effect is H_found − R_found: paired test-cmAP difference, mean over the 5 seeds.
- **WRONG CALLS** if the mean ≤ −0.01 **and** at least 3 of the 5 seed CIs lie entirely below 0.
- **RIGHT CALLS** if the mean ≥ +0.01 and at least 3 of the 5 seed CIs lie entirely above 0.
- Otherwise **NO DIFFERENCE**.
- Also reported: H_missed − R_missed (same rule, mirrored).

**Test 2, boundaries (suspect b):** H_found vs D_tp, same calls, human vs detector boundaries.
- **BOUNDARIES HURT** if H_found − D_tp ≥ +0.01 with CI lower bound > 0.
- Caveat: one human call can match more than one detector interval and the reverse, so the two sets are close to, but not exactly, the same calls.

**Suspect c:** D_tp vs D_all. **FALSE ALARMS HURT** if D_tp − D_all ≥ +0.01 with CI lower bound > 0.

**Descriptive (no rule), found vs missed human boxes:**
- duration;
- taxon;
- number of other human boxes overlapping it;
- whole-clip Perch logit for the box's own species;
- **added evidence** = the box's own-species per-call logit − its whole-clip logit (how much the crop tells Perch beyond the clip);
- detector boundary errors on matched pairs (start and end, signed).

**How the results steer the next step:**

| Result | Next step |
|---|---|
| WRONG CALLS | Detector weighted toward the calls that matter (the conditional GPU run). |
| BOUNDARIES HURT | Boundary refinement / padding. |
| FALSE ALARMS HURT | Stricter thresholds or a better combiner. |
| None of them | The gap is spread over all three, or lies in the crop classifier, which test 3 covers. |

---

## Test 3: a trained call head on Perch embeddings (`src/b78_box_embed.py`, `src/b79_call_head.py`)

**Embeddings.** Perch 2.0 `embedding` (1536-d) of the same V5 view, for:
- every human box;
- every UNION-F1 interval;

on train_fit / val / test / Jharkhand (the b41 window subset), with the same view code as b46. The `label` output is saved too, so the frozen baseline uses identical crops.

**Training labels (train_fit only):**
- human crop → its own species;
- detector crop → the species of every human box it matches (time-IoU ≥ 0.3), or none (background).
- Train on **human + detector crops together**, so the head sees detector-style crops at training time too.

**Models:**
- **linear** (logistic, per-species sigmoid);
- **MLP** (1536 → 512 → 362, ReLU, dropout 0.3).

Both: BCE, Adam lr 1e-3, weight decay 1e-4, batch 512, 30 epochs (linear) / 20 epochs (MLP), seed 1404. Linear vs MLP is picked on **val** fused cmAP.

**Honest train_fit outputs:** 5-fold cross-fitting grouped by recording (each train_fit crop scored by a head that never saw its recording). Val/test/Jharkhand use the head fitted on all train_fit crops. The learned fusion is then fit on train_fit as usual.

**Window features:** per-window max and mean of head logits over its detector crops. A window with no crop gets −8 (no evidence). Species with no train_fit positive crop get NaN, treated as 0 by the fit, as b47 does.

**Systems (all with the b47 L1 fit, λ on val):**

| System | Call-branch features |
|---|---|
| F_D | frozen Perch on UNION-F1 crops (= today's call branch) |
| T_D | trained head on UNION-F1 crops |
| F_D + T_D | both |
| F_D + BN and F_D + T_D + BN | the same, + BirdNET (L3) |
| F_H, F_H + T_H | human crops (descriptive: does the head also help the best case?) |

**Rule:** the head **HELPS** if test cmAP(F_D + T_D) − cmAP(F_D) ≥ +0.01 with CI lower bound > 0.
- Also reported: vs NONE, Jharkhand, val, the L3 versions, and P/R/F1 after the usual calibration.
- If it helps, the final model becomes F_D + T_D + BN, decided by val as in doc 56 §6.

---

## Conditional (not run until tests 1–3 are read)

- **Detector weighted toward difficult calls (GPU):** only if test 1 = WRONG CALLS. Its plan would be written as an amendment here first.
- **Head A trained on synthetic mixtures:** train windows mixed, labels = the union of both windows' labels. A separate plan, later.

## Rules

As docs 52 and 54: nothing above changes after results come in, any extra analysis is labelled post hoc, and test is never used to pick anything.

**Reading the CIs.** The test set is 41 recordings, so a real +0.01 effect may not reach significance. Results are therefore reported for val, test and Jharkhand together.

## Compute

One CPU job (`src/hpc_p57.sh`), running next to RT-DETR's GPU job:
1. Tests 1–2 on the CRNN boxes, in parallel processes. These use existing scores.
2. Embedding + label scoring of human and UNION-F1 boxes (16 shards).
3. Tests 1–2 again on the UNION-F1 boxes.
4. Test 3.

Results go in doc 58.

---

## Amendment 1 (29 Nov, about 06:00): two coverage checks

Written after the CRNN results of tests 1–2 (doc 58), and before any run of these checks. The CRNN result suggested, **post hoc**, that the detector's calls bunch into fewer windows and recordings. These two checks test that directly. They use only human calls and saved scores (`src/b80_coverage_checks.py`, job `src/hpc_p57b.sh`, queued after job 18234). They run for the CRNN, and for UNION-F1 once its per-box scores exist.

"Detector windows" = windows with at least one **found** human call.

| Set | What |
|---|---|
| H_detwin | **all** human calls, but only in detector windows |
| H_otherwin | all human calls in the other windows |
| R_spread (5 seeds) | random human calls, same total count as H_found, spread as widely as possible: windows in random order, one random call per window per round, repeated until the count is reached |
| R_found (5 seeds) | as in test 1 (the same seeds, reused) |

**Check A, which windows.** Measured as H_otherwin − H_detwin (test).
- **WINDOWS MATTER** if the difference is ≥ +0.01 with CI lower bound > 0.
- Also reported: H_detwin − NONE. If it is about 0, the calls inside detector windows add nothing *even when all of them are used*.

**Check B, spread.** Measured as R_spread − R_found, paired by seed (test).
- **SPREAD HELPS** if the mean is ≥ +0.01 and at least 3 of the 5 CIs lie above 0.
- Otherwise NOT SHOWN.

**Reported for every set (descriptive):** the number of calls, windows, (window, species) pairs and recordings covered on test and Jharkhand. Window coverage and species coverage are reported separately.

**Coverage-aware re-selection of detector intervals** (per-window cap, lower threshold) is **not** part of this amendment. If it is run, it will get its own amendment first, with the total number of crops (or false alarms per window) held comparable to today's, so any gain can't come from simply feeding Perch more crops.

---

## Amendment 2 (29 Nov, about 15:45): choose detector crops Perch is unsure about

Written after the doc 58 results (tests 1–3 and checks A/B) and before any run in this amendment.

**Why.**
- UNION-F1's found calls are ones whole-clip Perch already knows: own-species clip logit median 5.2, against 1.0 for missed calls.
- Check B showed that spreading calls alone does not help.
- So the test here is whether the *choice of crops inside the detector's own output* helps when it favours crops that tell Perch something new.
- No labels are used to select, so this is a deployable system.

**Candidate pool:** all UNION-F1 intervals (`results/plan52/union_f1/det_boxes.csv`), with their saved V5 Perch logits (`results/plan57/emb_union`). No new detector and no lower threshold, so the method cannot add calls; it can only choose among them.

**Novelty score of an interval** i in window w: `nov_i = max over species s of σ(P_crop[i,s]) · (1 − σ(P_clip[w,s]))`. That is, the most likely species the crop hears that whole-clip Perch does not already believe in. Both are raw Perch logits from the same ONNX.

**Selectors**, each keeping a fraction f ∈ {0.25, 0.50, 0.75} of intervals. The cut-off is a fixed score threshold set at the (1 − f) quantile over **train_fit** intervals, then applied unchanged to every split:

| Selector | Keeps |
|---|---|
| NOVEL_f | intervals with the highest novelty |
| CONF_f | intervals with the highest detector confidence (`conf`), for comparison |
| RAND_f (5 seeds) | each interval kept with probability f |
| D_all | all intervals (today's call branch, f = 1) |

**Each set:** per-window max/mean of crop logits, with whole-clip Perch where no crop is kept, then the b47 L1 fit with λ on val. NONE is as before.

**Picking f:** for NOVEL, f is picked on **val** L1 cmAP. CONF uses its own val-picked f. RAND is compared at NOVEL's f.

**Rules (test, bootstrap over recordings, 500, seed 1404):**
1. **KEEP:** L1(NOVEL_f*) − L1(D_all) ≥ +0.01 with CI lower bound > 0.
2. **SELECTION SIGNAL:** mean over seeds of L1(NOVEL_f*) − L1(RAND_f*) ≥ +0.01 and at least 3 of 5 CIs above 0.
3. Reported, no rule: NOVEL_f* vs CONF at its val-picked f, all f values, Jharkhand, val, and coverage counts (calls, windows, (window, species) pairs).

**If KEEP:** L3 (+ BirdNET) for NOVEL_f* and for D_all are reported with P/R/F1 after the usual calibration. The final model changes only if NOVEL_f* L3 beats UNION-F1 L3 on **val**, as in doc 56 §6.

**Expectation, stated before the run:** the upside is limited because no new calls are added. A null result means call selection has to happen in the detector itself (training weighted toward calls with low clip confidence), which would be a GPU run with its own amendment.

**Compute:** one CPU job (`src/b81_novel_select.py`, `src/hpc_p57c.sh`). Results go in doc 58.

---

## Amendment 3 (29 Nov, about 16:40): are the calls Perch is unsure about worth finding? (human-call ceiling)

Written after Amendment 2 (NOT KEPT) and before any run in this amendment.

**Why.** Amendment 2 showed that re-choosing among UNION-F1's own intervals cannot help, because the useful calls are mostly never proposed. Before any GPU time goes into a detector trained to *find* novel calls, this test asks whether such calls are worth finding. It uses human call timing, so it measures a ceiling: what a perfect novelty-seeking detector at today's call budget could reach.

**Pool:** all human calls, with their saved V5 Perch logits (`results/plan57/emb_human`).

**Novelty:** the same label-free score as Amendment 2, `nov_i = max_s σ(P_crop[i,s]) · (1 − σ(P_clip[w,s]))`.

**Budget:** f = the fraction of human calls UNION-F1 found, over all splits (test 1 matching, time-IoU ≥ 0.3), so the call count is comparable to H_found and R_found.

**Sets (b47 L1 fit, λ on val):**

| Set | What |
|---|---|
| H_NOVEL | human calls with novelty ≥ the (1 − f) quantile over train_fit human calls (label-free) |
| H_ANTI | human calls with the *lowest* novelty, same fraction (descriptive) |
| H_UNSURE | human calls whose *own-species* clip logit is lowest, same fraction. This uses labels, so it is descriptive only and is not a deployable selector. |
| H_found, R_found (5 seeds), NONE | reused from the test 1 UNION-F1 run (`results/plan57/decomp_union`) |

**Rule (test, bootstrap over recordings, 500, seed 1404):**
- **WORTH A DETECTOR** if the mean over seeds of L1(H_NOVEL) − L1(R_found_s) is ≥ +0.01 **and** at least 3 of the 5 CIs lie above 0.
- Otherwise **NOT SHOWN**.

**Also reported:** H_NOVEL − H_found, every set vs NONE, Jharkhand, val, and coverage counts (calls, windows, (window, species) pairs, recordings).

**What the result decides:**

| Result | Next step |
|---|---|
| WORTH A DETECTOR | Pre-register a GPU run: a detector whose training targets are weighted by call novelty (its own amendment, with the gate and KEEP rule as before) |
| NOT SHOWN | Novelty-guided detection is not pursued. The detector line closes with the doc 58 findings |

**Compute:** one CPU job (`src/b82_novel_ceiling.py`, `src/hpc_p57d.sh`). Results go in doc 58.

---

## Amendment 4 (29 Nov, about 17:30): fixed-grid crops instead of a detector

Written after Amendment 3 (NOT SHOWN, detector line closed) and before any run in this amendment.

**Why.** Every detector proposes the calls whole-clip Perch already knows, and post-processing its output cannot recover the calls it misses (Amendments 2–3). A fixed grid needs no detector and covers every part of every window, so no call can be skipped. The risk is that most grid crops contain no call.

**Crops (window-relative, the same V5 view as every other call branch: crop kept, the rest −20 dB, full frequency band, same Perch ONNX):**

| Grid | Crop length | Hop | Crops per 5 s window |
|---|---|---|---|
| G1 | 1 s | 0.5 s | 9 (0–1, 0.5–1.5, …, 4–5) |
| G2 | 2 s | 1 s | 4 (0–2, 1–3, 2–4, 3–5) |

Every window in the b46/b41 subset (train_fit, val, test, Jharkhand) is cropped, whatever its content. Scoring uses `src/b78_box_embed.py` with a grid boxes file.

**Systems:**
- per-window max/mean of crop logits, then the b47 L1 fit, λ on val (as for detectors);
- the grid (G1 or G2) is **picked on val** L1 cmAP (G*);
- L3 (+ BirdNET) for G* and for UNION-F1 (D_all), computed in the same run;
- descriptive: G* + UNION-F1 features together (L1 and L3).

**Rule (test, bootstrap over recordings, 500, seed 1404):**
- **KEEP** if L1(G*) − NONE ≥ +0.01 with CI lower bound > 0. This is the same rule every detector faced.
- Also reported: G* − UNION-F1 (L1 and L3), Jharkhand, val, P/R/F1 after the usual calibration, and both grids.

**Final model:** changes only if L3(G*) or L3(G* + UNION-F1) beats L3(UNION-F1) on **val**, as in doc 56 §6. Test is not used to pick.

**Compute:** one CPU job (`src/b83_grid.py`, `src/hpc_p57e.sh`). Results go in doc 58.

---

## Amendment 5 (29 Nov, about 18:00): Bird MixIT separation instead of a detector

Written while Amendment 4 (grid) was running and before any result from either. The user asked for both to be run.

**Why.** It attacks overlap directly, which was the project's original question, without any call detector. Separating a clip into sources, classifying each source and pooling is an established method (Denton, Wisdom & Hershey, ICASSP 2022), with public checkpoints.

**Model:** the Bird MixIT checkpoints, output_sources4 and output_sources8.
- Downloaded at the user's request from Google's research bucket (`gs://gresearch/sound_separation/bird_mixit_model_checkpoints`), Apache 2.0, about 230 MB.
- Stored in `models/bird_mixit` on the HPC.
- Used unchanged: no fine-tuning.

**Pipeline (`src/b84_mixit.py`), per window of the b41/b46 subset:**
1. Take the stored 5 s audio at 32 kHz, untouched.
2. Resample to 22.05 kHz, the separator's rate.
3. Separate into 4 or 8 sources.
4. Resample each source back to 32 kHz and apply `perch_normalize`.
5. Score each source with the same Perch ONNX and map the logits to the 362 vocab.

Checked on one clip: the sources sum back to the mixture (relative error about 1e-6).

**Systems:**
- per-window max and mean over sources, then the b47 L1 fit, λ on val (as for the call branch);
- 4 vs 8 sources **picked on val** (M*);
- L3 (+ BirdNET) for M*;
- descriptive: M* + UNION-F1, and M* + the val-picked grid from Amendment 4 if it exists, at L1 and L3.

**Rule (test, bootstrap over recordings, 500, seed 1404):**
- **KEEP** if L1(M*) − NONE ≥ +0.01 with CI lower bound > 0.
- Also reported: L1/L3 vs UNION-F1, Jharkhand, val, and P/R/F1 after the usual calibration.

**Final model:** changes only if an L3 system containing M* beats L3(UNION-F1), and the Amendment 4 systems, on **val** (doc 56 §6).

**Not done:** the "mixture-constrained" per-source clipping of Wang et al. (2026). The learned fusion already weighs the source features against whole-clip Perch.

**Compute:** CPU (`src/hpc_p57f.sh`), with `envtf` (TF 2.21). Results go in doc 58.

---

## Amendment 6 (29 Nov, about 19:15): the G1 grid in the final model's pipeline (V5 views)

Written after the Amendment 4 result and before any V5 grid score exists.

**Why.** Amendment 4's G1 grid passed its rule (L1 − NONE +0.018 [+0.003, +0.035]), but its fits used frozen-Perch crops. In that pipeline UNION-F1 L3 has val 0.584. The doc 56 final model has val 0.623 because it uses V5 views of the boxes. So the grid can only be compared with the final model in the V5 pipeline.

**Earlier work.** Doc 41 check B ran a *band-limited* 27-tile grid through V5 (+0.001, NOT YET). This amendment uses the full-band G1 grid from Amendment 4, unchanged. No grid is re-picked: G1 was picked on val in Amendment 4.

**Pipeline:**
- `results/plan57/grid/G1_boxes.csv` → `b46_box_scores.py` V5 (`--boxes_csv`) → `b61` audit (full coverage required);
- fits (`src/b86_grid_v5.py`, b64_fitlib, kind V5, λ on val):
  - NONE;
  - L1_D and L1_G (D = UNION-F1 V5 scores from `results/plan52/union_f1/scores`);
  - L3_D, L3_G, L3_G+D.
- Sanity check: L3_D must reproduce doc 56 (val 0.623, test 0.624).

**Rule (test, bootstrap over recordings, 500, seed 1404):**
- KEEP if L1_G − NONE ≥ +0.01 with CI lower bound > 0.
- Also reported: L1_G − L1_D, L3_G − L3_D, L3_G+D − L3_D, Jharkhand, val, calibrated P/R/F1, and CSR vs LF-1 (doc 41's grid failed on CSR).

**Final model:** the highest **val** among L3_D, L3_G and L3_G+D (doc 56 §6). It changes from UNION-F1 L3 only if L3_G or L3_G+D has higher val than L3_D.

**Compute:** one CPU job (`src/hpc_p57h.sh`), about 272k V5 views. Results go in doc 58.

**Note to Amendment 5 (19:58, before any MixIT fit has run).** Every cmAP and bootstrap in `b85_mixit_fit.py` now uses doc 56's species set (`B.inf`). That includes the 4 vs 8 pick on val and the final-model pick on val. Before, they used all scorable species, which the final-model comparison does not use (see doc 58, Amendment 6). Nothing else changes.

---

## Amendment 7 (30 Nov, about 01:20): improving the grid final model, with two tests

Written after Amendments 4–6 and before any result of these two tests. The user asked for both to be pre-registered and run.

**Reference:** the current final model **L3_G1** (1 s grid + whole clip + BirdNET; val 0.637, test 0.637, Jharkhand 0.472; doc 58 Amendment 6).

**Settings for both tests:**
- cmAP on doc 56's species set (`B.inf`).
- Bootstrap over recordings: 500, seed 1404.
- b47 / b64 learned fit with λ on val.

### 7a: multi-scale grid (1 s + 2 s)
- **System:** L3_G12 = G1 features + G2 features (each a per-window max and mean of frozen-Perch crop logits; existing `emb_G1`, `emb_G2`) + BirdNET.
- **Rule:** **KEEP** if test L3_G12 − L3_G1 ≥ +0.01 with CI lower bound > 0.
- **Also reported:** L1_G12 − L1_G1, Jharkhand, val, and calibrated F1.

### 7b: trained call head on grid crops
Same as doc 58 test 3 (`b79`), but on G1 grid crops, and **linear only**. Linear was picked on val in test 3, so there is no new pick.

**Training (train_fit only):**
- Inputs: the Perch embeddings of human call crops (`emb_human`) and of G1 grid crops.
- Human crop label = its own species.
- Grid crop label = the species of every human call it **covers**: time-IoU ≥ 0.3, or the crop contains ≥ 50% of the call's duration. Short calls inside a 1 s crop fail IoU 0.3, which is why the second condition is there.
- Hyperparameters: logistic head, BCE, Adam lr 1e-3, wd 1e-4, batch 512, 30 epochs, seed 1404; embeddings standardised on the training crops.

**Scoring:**
- train_fit grid crops get 5-fold out-of-fold logits (GroupKFold by recording).
- All other crops get the head fit on all of train_fit.
- Window features T_G = max and mean of head logits over the window's 9 crops.
- Species with no train_fit positive → NaN.

**System:** L3_G1+T = G1 features + T_G + BirdNET.

**Rule:** **KEEP** if test L3_G1+T − L3_G1 ≥ +0.01 with CI lower bound > 0.

**Also reported:** L1 versions, Jharkhand, val, and calibrated F1.

### Final model
Candidates: L3_G1, L3_G12, L3_G1+T.

A candidate replaces L3_G1 only if:
- it **passed its own KEEP rule**, and
- it has **higher val** than L3_G1.

If both qualify, the higher val wins. The top systems are already within 0.001–0.005 val of each other, which is why val alone is not enough here.

No other combinations are candidates. G12+T is reported as descriptive only.

**Compute:** one CPU job (`src/b88_grid_improve.py`, `src/hpc_p57i.sh`). Results go in doc 58.
