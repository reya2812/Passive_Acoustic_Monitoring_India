# PAM India: data preprocessing, baselines, problems and plan

*Status as of 13 November 2026. Sources: the team repo (`team_repo/`, commit e8cab67: `preprocessing/README.md`, `config.yaml`, `docs/01` and `docs/03`), the processed tables in `data/processed/`, and our result write-ups 07 (first Baseline 1) and 08 (Baselines A vs B). Every number below is copied from one of those; nothing is estimated.*

---

## 1. What the project is

We want a model that can listen to Indian field recordings (passive acoustic monitoring, PAM) and say **which animals are calling in each 5-second window**: birds, frogs, mammals and insects, including when several call at once.

- **Data:** the India Ecoacoustics Network (IEN) dataset, mainly *Type A*. Volunteers recorded 10-minute files across India and drew time–frequency boxes around calls of the species they cared about.
- **Starting model:** Google's **Perch 2.0**, a pretrained bird/animal sound model (EfficientNet-B3, about 102 M parameters, trained on about 1.5 M recordings of about 14,600 species). We keep it **frozen** and train only small parts on top.
- **This phase (the TA's direction):** build honest baselines first, measure where they fail, then choose methods to fix the failures.

---

## 2. Dataset and preprocessing (done, team pipeline)

The preprocessing is code in `team_repo/preprocessing/` (`python run.py <stage>`). It was run once by the team, and everyone uses the same output, so all results are comparable.

### 2.1 What is in IEN Type A

| Item | Value |
|---|---|
| Recordings | 1,703 files of 10 min, from 22 states/UTs |
| Contributors (volunteers) | 35 |
| Classes | 362 species-rank classes (keyed by GBIF id) |
| Boxes after cleaning | 36,381 of 36,737 annotation rows |
| Boxes per taxon | Birds 18,881 · Frogs 16,243 · Mammals 786 · Insects 445 · Fish 11 · Reptile 1 |
| Audio quirks | Many files are 48 kHz, 417 are stereo, 92 are below 32 kHz (cannot reach 16 kHz), 31 above 96 kHz |
| Real call loudness (box SNR) | median 19 dB; 5th–95th percentile 1–37 dB |

### 2.2 Pipeline stages and why each one exists

| Stage | What it does | Why |
|---|---|---|
| `inspect` | Prints the real CSV columns and flags any mismatch with `config.yaml` | The IEN schema had surprises: files without `.wav` extension, sequence numbers that differ between zip and CSV, Python-style dicts instead of JSON |
| `index` | Joins metadata and boxes, removes personal data (emails), reads true sample rate and length, cleans boxes, keys species by GBIF id | One clean table of recordings and boxes |
| `splits` | Assigns whole **contributors** to train / val / test, and holds out one state for `test_region` | Prevents leakage: one person uses the same recorder, sites and labelling habits everywhere |
| `cache` | One 32 kHz, mono, 16-bit FLAC per recording (`resample_poly`; never loudness-normalised) | Perch expects 32 kHz mono; keeping the level untouched keeps the real SNR |
| `windows` | Cuts 5 s windows and attaches every box that touches a window, with per-box SNR, polyphony, overlap type and taxon mix | Perch works on 5 s inputs; the tags let us break results down by difficulty |
| `noise-bank` | Background (noise-only) windows with level and type | For augmentation and hard negatives |
| `qc`, `export` | Leakage checks, strata tables, spectrogram plots; a hand-off package with SHA-256 checksums | So every teammate gets byte-identical data |

**Box cleaning** (`cleaning_report.csv`):

| Rule | Boxes dropped |
|---|---|
| Failed volunteer validation | 54 |
| Missing time or frequency | 20 |
| End ≤ start | 5 |
| High ≤ low frequency | 3 |
| Entirely above 16 kHz or the file's Nyquist | 140 |
| Recording whose boxes start > 5 s past the audio end (6 recordings, all their boxes) | 131 |
| Box starting after the file end (≤ 5 s) | 3 |
| **Kept** | **36,381 of 36,737** |

Two more flags are kept rather than dropped:
- **10,223 frog boxes** (one team) carry a placeholder 1–44,000 Hz band. They are used for time and species only (`freq_annotated = False`).
- **1,030 boxes** are only identified to genus or family (`is_species = False`).

### 2.3 Splits

- **Unit:** whole contributor; seed 1404; a seeded local search balances every taxon across splits and keeps few test species unseen in train.
- **Region test:** **Jharkhand** is held out entirely as `test_region`. Its 3 contributors recorded nowhere else, so this costs no training data.
- **Exception for frogs:** two teams hold about 97% of all frog boxes and share no frog species. They are split **by recording night**, otherwise every frog species of a team would land in one split. Caveat: the same frog sites appear in train and test.

| Split | Recordings | Windows used |
|---|---|---|
| train | 1,218 | 37,144 |
| val | 204 | 7,882 |
| test | 152 | 2,756 |
| test_region (Jharkhand) | 129 | 773 |

### 2.4 Windows and labels

- **5 s windows.** Training windows overlap (2.5 s hop): every window with a call, plus call-free windows numbering 20% of the call windows. Evaluation windows don't overlap (5 s hop).
- **Label of a window:** multi-hot over the 362 species whose boxes fall in it (`IENWindows` / `multi_hot` in `pam/augment.py`).
- **Model input:** Perch's own normalisation (`perch_normalize`: remove the mean, scale the peak to 0.25). This is applied at the input only, never to the stored audio.
- **Difficulty tags** per window (all Type A windows in use): overlap type none 32,478 · empty 11,850 · time-and-frequency overlap 1,976 · time-only overlap 1,481 · same-species overlap 770. SNR bins >12 dB 21,580 · 6–12 dB 7,487 · 0–6 dB 4,949 · <0 dB 2,688.
- **Unboxed audio is "unlabelled", not "empty".** Volunteers boxed only their target species, so an "empty" window can still contain real calls. This matters for every precision number below.
- **Perch's grid is coarse in frequency.** Its 16 × 4 map has 4 frequency bands (60–945, 945–2,863, 2,863–7,013, 7,013–16,000 Hz). Most bird and insect calls fall in just two of them.

---

## 3. Baselines (done)

### 3.1 Two different runs, and which one counts

| | First run (doc 07) | **Team-protocol run (doc 08), the one that counts** |
|---|---|---|
| Windows and labels | my own windowing of the export | the team's `IENWindows`, splits, vocabulary and `perch_normalize` |
| Models | 1a Perch's own classifier; 1b logistic regression on Perch embeddings | Baseline A (no mixing) vs Baseline B (with mixing), plus Perch's own classifier as a reference |
| Status | superseded; kept as a record | used for the review |

The numbers differ between the two runs because the windows, labels and normalisation differ, not because anything was wrong.

### 3.2 How Baselines A and B were built

**Kept identical in A and B:**
- the same frozen Perch 2.0 ONNX file (SHA-256 `bf0c8467…`)
- the same windows, labels, splits and normalisation
- the same classifier: one-vs-rest logistic regression on the 1,536-d embedding, with standardised features, positives up-weighted per class, and L2 chosen on val cmAP from {0.1, 0.3, 1, 3}

**The only difference:**

| | Training data |
|---|---|
| **Baseline A** | the 37,144 real training windows |
| **Baseline B** | 2 fixed "epochs" of the team's on-the-fly mixing: `IENWindows(train, MixConfig(p_mix=0.5))`, seed 1404 |

**How a mixture is made:** with probability 0.5, a 1–5 s piece of another recording (by a different contributor where possible) is added at −6 to +6 dB with 20 ms fades, and the label is the **union** of both clips' labels. 37,182 of the 74,288 training items were mixtures. Labels per clip went from 0.93 to 1.47, and clips with 2+ species from 11.1% to 45.3%.

**Never augmented:** val, test and test_region.

**Evaluated by:**
- cmAP (per-species average precision, averaged; our main number), sample mAP, AUROC
- F1, precision and recall at per-species thresholds tuned on val
- breakdowns by taxon, SNR bin, polyphony, overlap type and cross-taxon overlap, plus seen vs unseen species
- a 500× bootstrap over recordings for the B − A difference

**Why logistic regression instead of a torch training loop:** for a frozen encoder plus a linear layer this is the same model, but it trains exactly (convex) and fits a laptop CPU. Perch features were computed once for A, and once more for each of B's mixtures (Intel Mac, 4 processes × 2 threads).

### 3.3 Results

| | Baseline A | Baseline B | B − A [95% CI] | Perch's own classifier |
|---|---|---|---|---|
| val cmAP | 0.456 | 0.457 | +0.001 | 0.515 |
| **test cmAP** | **0.387** | **0.365** | **−0.022 [−0.040, +0.001]**, P(B > A) = 0.04 | 0.581 |
| test_region cmAP | 0.289 | 0.274 | −0.015 [−0.038, +0.006] | 0.418 |
| test precision / recall (val thresholds) | 0.24 / 0.51 | 0.17 / 0.57 | | 0.51 / 0.61 |
| test single-species top-1 | 0.72 | 0.71 | | 0.48 |

*(Perch's own classifier only covers the 341 species it has labels for. On those same 341 species, test cmAP is A 0.398 and B 0.374.)*

**What the results say:**

1. **Mixing did not help.** B is 2.2 cmAP points below A on test, and the CI only just reaches zero. On held-out-region test the gap is smaller and not significant.
2. **Mixing made the classifier more willing to name several species, not better at telling them apart.** On test, recall rose on every overlap slice: 2 species 0.33 → 0.44, time-only overlap 0.27 → 0.40, cross-taxon overlap 0.30 → 0.40. Precision fell from 0.24 to 0.17. cmAP improved only on the hardest slices (3+ species 0.193 → 0.215; cross-taxon 0.307 → 0.322).
3. **Perch's own classifier beats both trained classifiers on cmAP.** The trained classifiers win on ranking species *within* a window (they learn which species occur at these sites) and on frogs (0.49 vs 0.35).
4. **11 test species never appear in training.** A and B score about 0 on them, while Perch's own classifier scores 0.61 on the 9 of them it can name.
5. **The region shift is the biggest effect.** cmAP falls from val to test to test_region for every model (A: 0.46 → 0.39 → 0.29).
6. **Many false alarms.** 65–67% of empty test windows (92–98% in test_region) get at least one detection.

**A bug found and fixed during this run:** 8 species have val examples but no training examples. Each got a constant score, and tuning a threshold on tied scores made them "fire" on every window. The fixed rule: species never seen in training never fire, and species with no usable val tuning fall back to probability 0.5. This changed only the threshold metrics (precision went from 0.04 to 0.24). cmAP and the B − A comparison were never affected. Re-checking the first run (07) with the fixed rule changed nothing by more than 0.02.

---

## 4. Problems and shortcomings

Each one has the evidence that shows it. "Data" problems come from the dataset itself; "model" problems come from how the baselines are built.

| # | Problem | Kind | Evidence |
|---|---|---|---|
| 1 | **Incomplete labels.** Volunteers box only their target species, so "empty" or "negative" audio often holds real calls. Training treats them as negatives, and evaluation counts detections of them as false alarms. | Data | 65–98% of empty windows get a detection; part of this is real unlabelled calls |
| 2 | **Mixing does not fix overlap with a frozen, pooled embedding.** A single linear layer per species cannot pull two sounds apart once Perch has averaged them into one 1,536-d vector. | Model | B − A = −0.022; overlap recall up, cmAP flat or down |
| 3 | **Union labels can be wrong.** A pasted call at −6 dB, or one only partly inside the pasted piece, still counts as present. | Model / augmentation | 100% of mixtures kept at least one partner label; precision fell 0.24 → 0.17 |
| 4 | **Few examples per species, so the linear classifiers trail Perch's own.** | Model | same-species cmAP on test: Perch 0.581 vs A 0.398 |
| 5 | **Unseen species.** A trained classifier cannot detect species it never saw. | Data / model | 11 unseen test species, cmAP ≈ 0 for A and B |
| 6 | **Perch's label gap.** 21 IEN species (7,235 boxes) have no Perch label, mostly Western Ghats frogs (e.g. 5 *Raorchestes*). There are also 35 name changes between IEN/GBIF and Perch. | Model / data | name map (doc 07); Perch's frog cmAP 0.35 vs A 0.49 |
| 7 | **Region and contributor shift.** Performance drops sharply on new people, sites and states. | Data | A: 0.46 → 0.39 → 0.29 (val → test → test_region) |
| 8 | **Poor calibration and many false alarms at fixed thresholds.** | Model | precision 0.17–0.24 on test, 0.09–0.11 on test_region |
| 9 | **Coarse frequency resolution.** Perch's 4 frequency bands cannot separate calls that overlap in time but differ in pitch. | Model | grid band edges (§2.4); time-and-frequency overlap cmAP 0.335 (A) vs 0.380 for no overlap |
| 10 | **Small, uneven taxon coverage.** Frogs and mammals rest on 7 test classes each, insects have almost no species-level labels, and frogs are split by night (same sites in train and test). | Data | per-taxon table; split rules |
| 11 | **Statistical fragility.** Only 35 contributors, so scores depend on who lands in test; we have one mixing seed and one split seed. | Evaluation | wide bootstrap CIs (e.g. A test 0.358–0.481) |
| 12 | **No precision test set.** Because of problem 1, no IEN split can measure true false positives. | Evaluation | label completeness flag = `target_species_only` |
| 13 | **Gaps against the team's baseline plan.** Not yet done: 3 mixing seeds, BirdNET v2.4 and BirdMAE baselines, and the IEN Type B (file-level) and background subsets (113 background windows had no audio). | Process | team plan `docs/03` |

---

## 5. Plan: how we will fix them, and with what methods

Ordered by how directly each step answers a measured problem and how cheap it is. Each fix comes with the number that will show whether it worked.

### 5.1 Quick wins (days; reuse cached features)

| Fixes | Method | How it works | Success measure |
|---|---|---|---|
| 4, 5, 6 | **Combine Perch's classifier with the trained classifier** (score fusion, or Perch's logits as extra inputs to the classifier) | Use Perch's own scores where it knows the species, and the trained classifier where it does not (local frogs, unseen-by-Perch species) | test cmAP above both 0.581 (Perch) and 0.387 (A) on all classes; unseen cmAP > 0 |
| 8 | **Per-species calibration** (Platt scaling fitted on val) | Turns raw scores into probabilities, so one threshold rule works across species | precision at fixed recall; calibration error |
| 11 | **More seeds** (mixing seeds 1404–1406; a second split seed) | Re-run A and B as the team plan asks | mean ± spread of B − A |
| 3 | **Mixing variants:** keep a partner's label only if its call is loud and long enough ("drop-if-quiet", box-aware pooling); p_mix 0.25 | Removes the false "present" labels mixing creates | B − A CI; precision on overlap slices |
| 1, 8 | **Listen to a sample of "false alarms"** | Measures how many are real unlabelled calls | % of false alarms that are real calls |

### 5.2 Core methods (weeks; the project's novelty)

| Fixes | Method | How it works | Success measure |
|---|---|---|---|
| 1 | **Contributor-aware positive–unlabelled (PU) loss** (main novelty) | For each file, the species its volunteer boxed are the "target set". Unboxed audio counts as a **negative** only for target species (weighted by that volunteer's miss rate). For all other species it is **unlabelled**, trained with a non-negative PU risk using a per-species prior. | recall at fixed precision on our fully labelled set; must beat "unboxed = negative" and simple loss masking |
| 5, 6 | **Taxonomy-aware partial labels + open-set output** | Genus/family-only boxes (1,030) supervise genus/family outputs through a noisy-OR over their species. When species confidence is low, the model reports the deepest confident rank ("unknown *Raorchestes* frog"). | accuracy of the deepest correct rank on the 11 unseen species; known vs unknown AUROC |
| 2, 9 | **Multi-scale time–frequency head** on intermediate Perch stages (32 × 8 and 63 × 16 cells instead of 16 × 4) | Calls that share time but differ in pitch land in different cells, so they are no longer averaged together | cmAP on the time-and-frequency overlap slice (A: 0.335) |
| 2 | **Set-prediction head** (second novelty): a small transformer decoder with about 8 learned queries, matched one-to-one to true calls (Hungarian matching, as in DETR); queries grouped by taxon | Two overlapping calls become two outputs, and a loud bird cannot take the slot a frog chorus needs | cmAP and recall at 2 and 3+ species and cross-taxon (A: 0.327 / 0.193 / 0.307) |
| 2, 3 | **Re-test mixing where features can change:** mixing combined with fine-tuning Perch's last block, or with an attention head on the spatial map | Mixing should only pay off once the model can learn new features for mixtures | B − A on the overlap slices with the new head |
| 7 | **Per-site embedding normalisation; leave-one-state-out evaluation** | Reduces recorder and site differences | test_region cmAP (A: 0.289) |
| 8 | **Noise-conditioned calibration** (a small head predicts noise type: rain, insect chorus, wind…; calibrate per species and noise type) | False alarms rise in specific noise conditions | calibration error by noise type |

### 5.3 Data work (runs alongside)

| Fixes | Action | Why |
|---|---|---|
| 1, 12 | **Fully label 2–4 h of held-out audio** (every audible call boxed), chosen with the team's `rank-annotation` stage, which picks windows where Perch hears many species, plus dawn/dusk chorus | The only honest precision and overlap test set |
| 2 | **Cross-taxon synthetic mixtures** (`run.py synth`, 1–5 species, half forced cross-taxon, SNRs drawn from the real 1–37 dB range) and **real pair sums** (`run.py pairs`) | Training data for the overlap methods; never used for testing |
| 13 | **Add Type B (file-level labels) and the background subset** | Type B through a multiple-instance loss; background windows as hard negatives and a noise bank |
| 13 | **Run A vs B on BirdNET v2.4 and BirdMAE** (with an attentive probe for BirdMAE) | Shows whether the findings hold beyond Perch, and which backbone to build on |
| 10 | **Contributor-pure frog split as a sensitivity check; insects at family/order level** | Tests the frog caveat; gives insects a usable label level |

### 5.4 Order of work

1. **Now:** quick wins in 5.1 (fusion, calibration, seeds), and start the full labelling.
2. **Next:** multi-scale head, then the contributor-aware PU loss and taxonomy labels (the core result).
3. **Then:** set-prediction head on the overlap data; re-test mixing with a trainable head; region and noise calibration.
4. **Throughout:** report every number by taxon, SNR, overlap type, polyphony and region, on IEN test, test_region and our fully labelled set.

---

## 6. Where everything is

| What | Where |
|---|---|
| Preprocessing code and docs | `team_repo/preprocessing/` (`README.md`, `config.yaml`, `pam/`) |
| Processed tables | `team_repo/preprocessing/data/processed/` |
| First Baseline 1 (superseded) | `07_Baseline1_Results.md`, `results/baseline1/` |
| Baselines A vs B | `08_Baseline_A_vs_B_Results.md`, `results/team_baselines/`, share zip `PAM_India_Baseline_A_vs_B_Results_2026-11-13.zip` |
| Baseline code | `src/b11_extract_team.py` (features), `src/b12_team_baselines.py` (fit and evaluate), `src/b13_report_tables.py` (tables), `src/b04_baseline1.py` (solver) |
