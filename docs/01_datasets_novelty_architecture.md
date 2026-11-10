# PAM India: datasets, novelty and architecture

> Live, editable version: https://claude.ai/artifact/8zMwQCMtMdoknckG9z3L2c (exported 2026-11-10; the live doc is the latest).

Nov 7, 2026 · @Rohan Goyal

## Summary

Use IEN only (Type A, Type B, background), drop BirdCLEF and Xeno-canto, and reposition the novelty around the thing that makes IEN unusual: it is **crowd-sourced, multi-taxon, box-labelled, and incomplete**. "New dataset" alone is not a contribution reviewers accept; a method that learns correctly from this kind of data, plus the first benchmark on it, is.

| Decision | Choice |
| --- | --- |
| Datasets | IEN Type A, Type B, background subset; 2–4 h of our own exhaustive labels as the only precision test set |
| Main novelty | Learning detectors from crowd-sourced, incomplete strong labels: contributor-aware positive-unlabelled loss with taxonomy-aware partial labels |
| Supporting contributions | Cross-taxon set prediction for overlapping calls (second novelty); first stratified benchmark of BirdNET / Perch 2.0 / BirdCODE on IEN; open-set (unseen-species) evaluation; noise-conditioned calibration |
| Architecture | Frozen Perch 2.0 with a multi-scale time–frequency head (strides 8/16/32), replacing pooling over the coarse 16 × 4 map |
| Preprocessing | Done as code: `D:\DL Project\preprocessing`, tested end to end on a fake IEN with the documented schema |

One open item blocks real numbers: downloading IEN from Zenodo. Zenodo and Hugging Face were not reachable from this session, so the schema comes from the group's plan, and the code's first stage checks it.

## What to correct in the earlier documents

The three PDFs are mostly sound on principles (group splits, synthetic data for training only, an exhaustive test set). These points are wrong or weaker than they look.

| Claim in the PDFs | Problem | Fix |
| --- | --- | --- |
| BirdCLEF 2024 and Xeno-canto as extra sources | BirdCLEF covers 182 Western Ghats birds only; Xeno-canto is focal, file-labelled audio. Neither has frogs, insects or mammals with boxes, so they dilute IEN's multi-taxon, strong-label advantage and add focal-to-soundscape shift | Drop both. Mine rain and insect noise from IEN itself |
| "No per-file loudness normalisation" to protect SNR | A gain on the whole window does not change SNR. Perch-hoplite feeds Perch mean-removed windows peaked at 0.25; skipping that feeds the model out-of-range levels | Store raw audio; apply Perch's per-window normalisation at model input only |
| Region pooling over the 16 × 4 spatial map as the core method | With mel spacing the 4 frequency cells are 60–945, 945–2,863, 2,863–7,013 and 7,013–16,000 Hz. Most bird and insect calls sit in two cells, so frequency-separated overlaps cannot be split. Voxaboxen already does box detection on a frozen encoder | Multi-scale head on intermediate backbone stages (32 × 8 and 63 × 16 cells) |
| Split by contributor × state | The same person reuses device and annotation habits across states, so this still leaks | Split by contributor; a contributor in a held-out state goes wholly to the region test |
| Unboxed Type A audio used as "empty" negatives | Type A labels target species per file, so empty windows can hold real calls. Training on them teaches the model to miss calls | Treat unboxed regions as unlabelled (the basis of the new novelty) |
| "Strongest claim is the benchmark" | A benchmark on someone else's new dataset is a short paper at best, and the IEN authors can publish one any day | Lead with a method that needs IEN's properties; the benchmark supports it |
| "Sellable" | IEN is non-commercial (CC-BY-NC), so a model trained on it cannot be sold without permission | See the last section |

I could not confirm IEN's Zenodo schema, the background subset's categories, or whether contributors used BirdNET to find calls. The press coverage gives 518 species, 5,815 minutes, 25 states and 59 contributors ([civilsdaily](https://www.civilsdaily.com/news/indias-first-open-access-ecoacoustic-biodiversity-dataset/), [hindiwire](https://www.hindiwire.in/india-wildlife-sound-ai-library)), consistent with the PDFs.

## Final datasets

Everything comes from IEN except our own exhaustive test set. Sizes are from the project PDFs and still need checking against Zenodo.

| Dataset | Labels | Size | Role | In test? |
| --- | --- | --- | --- | --- |
| IEN Type A | Time–frequency boxes, target species per file | 3,311 min, 36,718 boxes | Main training; source of crops for mixtures; val / test / region-test splits | Yes, for recall and ranking metrics |
| IEN Type B | File-level species list | 2,504 min, 27,455 records | Weak (bag) supervision via multiple-instance loss | No |
| IEN background | Noise only, by type | Not confirmed | Hard negatives; noise bank for mixtures | As negatives only |
| Rain / insect noise mined from IEN | Perch's own rain / insect classes on unboxed windows, then checked by ear | Target \~1 h | Fills the noise types the background subset may lack | No |
| Own exhaustive annotation | Every audible call boxed | 2–4 h, stratified by noise, overlap, taxon | The only set where false positives can be counted | Yes, only here for precision |
| Synthetic mixtures | Exact boxes by construction | \~20,000 × 5 s | Training only, with controlled SNR and overlap | Never |

**Splits.** Whole contributors go to one split. One or two non-Western-Ghats states are held out entirely (`test_region`) for the transfer test. Species that appear in test but never in train are kept and become the open-set evaluation.

**Fallback if rain is scarce.** Record 30 minutes of rain on campus during the monsoon tail, or use the rain and insect classes of FSD50K (CC-BY, mostly) as a last resort, flagged as out-of-domain.

## Novelty: learning from crowd-sourced, incomplete strong labels

The publishable idea is a training method that knows *what each contributor was and was not looking for*. Every crowd-sourced PAM dataset (IEN now; the same model fits iNaturalist sounds and citizen-science box sets later) has this problem, so the method outlives our dataset.

**The problem, concretely.** An IEN Type A file has boxes only for the species its contributor chose to label. An unboxed second of audio means one of three things: no call; a call of a labelled species the annotator missed; or a call of a species the annotator was not labelling. Standard training treats all three as negatives, which teaches the detector to ignore real calls. Treating all as unknown throws away real negatives.

**The method has three parts.**

1. **Contributor-aware positive-unlabelled (PU) loss.** For each file, the species its contributor boxed are the *target set*. Inside the target set, unboxed regions are near-certain negatives (weighted by a per-contributor miss rate). Outside it, they are unlabelled and trained with a non-negative PU risk using a per-class prior.
2. **Taxonomy-aware partial labels.** Boxes identified only to genus or family (3.5% of Type A) supervise a genus or family output as "any species in this group", computed as a noisy-OR over its species. Nothing is thrown away and no false species is invented.
3. **Rank-adaptive open-set output.** The head predicts species, genus, family and class together. When species confidence is low, it reports the deepest confident rank ("unknown Rhacophorid frog"). IEN's 518 species and the unseen-in-train species from our splits test this directly.

```latex
\mathcal{L} = \sum_{c \in S_f} \mathrm{BCE}(p_c, y_c; w_k) + \lambda \sum_{c \notin S_f} \mathcal{R}_{\mathrm{nnPU}}(p_c; \pi_c) + \mu \sum_{g} \mathrm{BCE}\big(1 - \textstyle\prod_{s \in g}(1 - p_s),\, y_g\big)
```

Here S\_f is file f's target set, w\_k the miss-rate weight of contributor k, π\_c the class prior, and g a genus or family with a partial label.

**How it differs from prior work.**

| Work | What it handles | What it lacks that we add |
| --- | --- | --- |
| [Patel & Yin 2026](https://arxiv.org/abs/2608.03977) | PU weighting for window-level presence, reliability per source dataset (BirdCLEF+ 2026) | Per-contributor target sets, box-level labels, taxonomy, non-bird taxa |
| [Fonseca et al. 2020](https://arxiv.org/abs/2005.00878) | Masking likely-missing negatives at clip level (AudioSet) | Strong labels, annotator structure |
| [DCASE 2024 Task 4](https://dcase.community/challenge2024/task-sound-event-detection-with-heterogeneous-training-dataset-and-potentially-missing-labels) | Missing labels across merged datasets, masked per dataset | Per-annotator target sets inside one dataset |
| [Voxaboxen, Mahon et al. 2025](https://export.arxiv.org/pdf/2503.02389) | Overlapping box detection on a pretrained encoder | Incomplete labels, open-set taxonomy |
| [BirdCODE 2026](https://sciety.org/articles/activity/10.64898/2026.07.31.742086) | Frame-level bird detection at scale | Non-bird taxa; recall 0.27 at 0.5 threshold on soundscapes (per our PDFs) |

I found no published benchmark of BirdNET, Perch or BirdCODE on IEN, and no work on contributor-level target sets in bioacoustics. Search was limited to the open web; do a Scopus / Google Scholar pass before submission.

**Hypotheses we can test in 12 weeks.**

- H1: Treating unboxed Type A audio as negative lowers recall on our exhaustive set; the contributor-aware PU loss recovers it at equal precision.
- H2: Using genus-level boxes and rank-adaptive output gives correct genus or family calls for species unseen in training.
- H3: The multi-scale head beats region pooling on the 16 × 4 map for time-overlapping calls in different bands.
- H4 (secondary): Noise-conditioned calibration lowers calibration error under rain and insect chorus.

The stratified benchmark (by noise type, SNR, overlap type, taxon, region) is the evaluation for all four, and a contribution on its own.

## Second novelty: every species in overlapping calls

Labelling several species in one frame is not new by itself: multi-label output is standard in BirdCLEF and in polyphonic sound event detection. The gap is narrower and real. **Every overlap method we found is birds only, and none reports results split by how the calls overlap.** Indian audio is the opposite case: a bird singing over a frog chorus over cicadas, from different taxa.

**Prior work.**

| Work | How it handles overlap | Data | Gap we fill |
| --- | --- | --- | --- |
| [MixIT separation, Denton et al. 2022](https://www.research.google/blog/separating-birdsong-in-the-wild-for-classification/) | Separate into channels, classify each, take the max | Real field recordings; separator trained on summed recordings | Birds only; over-separation lowers the loudest song's score |
| [Mixture-constrained max pooling, Wang et al. 2026](https://arxiv.org/abs/2607.03221) | Separation + caps channel scores at the mixture's score | Xeno-canto mixtures; Finnish and Madagascan field clips (58% and 46% multi-species) | Birds only; 80–88% of separation's score changes were false-positive gains; no per-overlap results |
| [Voxaboxen, Mahon et al. 2025](https://neurips.cc/virtual/2025/131507) | Detection that allows overlapping time boxes | Birds and zebra finches; synthetic set with controlled overlap | No frequency, no cross-taxon, labels assumed complete |
| [PolyBirdMix](https://huggingface.co/datasets/mcht67/PolyBirdMix-early-version) | Synthetic mixtures with set polyphony (number of simultaneous callers) and SNR | BirdSet recordings, \~1.3 M mixtures | Birds only, non-Indian; a dataset, no method |
| Perch / BirdNET / BirdCODE | One score per species per window, or per frame | Mostly birds | Loud calls dominate the window |

**What we claim.** A separation-free detector that outputs the *set* of calling animals in each window, across taxa, evaluated by overlap type.

1. **Set-prediction head.** On the multi-scale Perch features, a small transformer decoder with N learned queries (N about 8). Each query outputs one call: a time–frequency box, a species / genus / family / class label, or "no call". Training matches predictions to true calls one-to-one (Hungarian matching, as in DETR). Two overlapping calls therefore become two outputs, and the model also says how many animals are calling. This replaces the per-cell event head in the diagram; the per-cell head stays as an ablation.
2. **Taxon-split queries.** Queries are grouped by class (bird, frog, insect, mammal), so a loud bird cannot use up the slot a frog chorus needs. This is the cross-taxon part no prior work has.
3. **Overlap-stratified benchmark.** Every metric reported by polyphony (1, 2, 3+ callers) and overlap type (time only vs time and frequency) and by taxon pair. The pipeline already tags overlap type per window.

**Hypotheses.** H5: set prediction beats per-window and per-cell heads on windows with 2+ callers, with the largest gain for cross-taxon pairs. H6: gains shrink when calls share both time and band, which tells you where separation would still be needed.

**Getting the data.** Real overlapping, fully labelled audio is the bottleneck. Combine five sources, cheapest first.

| Source | How | Labels | Use |
| --- | --- | --- | --- |
| Overlaps already in IEN Type A | `run.py windows` tags `time_only` / `time_freq` windows from existing boxes | Real, but undercounted (target species only) | Training and a first real overlap test |
| Cross-taxon synthetic mixtures | Extend `run.py synth`: paste clean IEN bird, frog, insect and mammal crops over IEN backgrounds with set polyphony 1–5, forced cross-taxon pairs, SNRs from real IEN boxes, distance filtering (quieter, duller far calls) | Exact boxes | Main training data for overlap; never test |
| Sums of two real windows | Add two real IEN windows from different files (the MixIT trick); the label is the union of both windows' labels | Real acoustics, union labels | Bridges the synthetic-to-real gap |
| Targeted exhaustive annotation | Rank unlabelled IEN windows by how many species Perch or BirdNET scores highly, plus dawn and dusk chorus hours; annotate the top 1–2 h fully | Real, complete | The only honest overlap test set; part of the 2–4 h already planned |
| Own campus recordings | 1–2 dawn and dusk sessions with a phone or AudioMoth, annotated fully | Real, complete, yours to license | Extra test data and the basis of anything sellable |

**Optional outside data, for frogs and insects only.** [AnuraSet](https://www.nature.com/articles/s41597-023-02666-2) (Brazilian frogs, 27 h, multi-label time boxes, CC0) and [ECOSoundSet](https://arxiv.org/pdf/2504.20776) (European crickets and cicadas, time–frequency boxes, some fully labelled, mixed licences) can pretrain the frog and insect queries if IEN has too few. [PteroSet](https://arxiv.org/html/2605.20578v1) (Colombian birds, 74 h, CC BY 4.0) reports about 20% of its boxes overlapping another in time, 60% of those also in frequency; use it as an outside check that our overlap method generalises. None replaces IEN, and none goes into the Indian test set.

Voxaboxen's own paper and the CBAM overlap paper on ResearchGate could not be opened from here; check them before submission.

## Proposed architecture

Keep Perch 2.0 frozen and train only small parts on top. Instead of pooling the coarse 16 × 4 map, tap three backbone stages so calls that share time but differ in band get separate cells.

![Proposed architecture](figures/architecture.png)

- **Backbone.** Perch 2.0 through the PyTorch port, with forward hooks on the stride-8, 16 and 32 stages. Frozen, so training fits one GPU and the backbone's transfer quality is kept.
- **Feature pyramid.** 1 × 1 convs to 256 channels, top-down upsample and add, one 3 × 3 conv. Output is a 63 × 16 grid (about 80 ms × one-sixteenth of the mel range per cell). Roughly 2–3 M trainable parameters.
- **Event head.** Per cell: an objectness score plus logits for species, genus, family and class. Events are peaks in objectness grouped into boxes; window and minute scores are the max over events. Unseen species fall back to the deepest confident rank.
- **Context head.** A small MLP on the pooled 1,536-d embedding predicts noise type (wind, traffic, voices, rain, insect chorus, quiet). It selects the calibration and gives the noise strata on unlabelled field audio.
- **Calibration.** Platt scaling per species and noise type, fitted on a validated subset kept apart from the test set.
- **Training mix per batch.** Real Type A windows, synthetic mixtures, Type B bags and background windows, roughly 4 : 2 : 1 : 1, each with the loss that fits its labels (dashed box).

The earlier region-pooling method stays as the main baseline, so H3 tests it directly.

## Preprocessing: plan and code

The pipeline is written and in `D:\DL Project\preprocessing`. It ran end to end on a fake IEN built with the documented schema (mixed sample rates, stereo files, a failed box, a genus-level box, a box above 16 kHz, a duplicate Type B file); every cleaning rule fired and QC passed. Real numbers come once IEN is downloaded.

1. `inspect` — prints the real CSV columns and flags any mismatch with `config.yaml`. Run first; the schema is from the group's plan, not verified here.
2. `index` — joins metadata and annotations, drops personal data, reads true sample rate and duration, drops failed / malformed / above-16 kHz boxes, keys species by GBIF `usageKey`, flags genus-level boxes, removes Type B and background files that duplicate Type A by content hash. Writes a cleaning report and per-state counts.
3. `splits` — contributor-grouped greedy split (70/15/15 of boxes) that maximises train species coverage, optional held-out states, and asserts no contributor or audio hash crosses splits. Reports species unseen in train.
4. `cache` — one 32 kHz mono FLAC per file, never loudness-normalised.
5. `windows` — 5 s windows (2.5 s hop for training, back-to-back for evaluation), boxes attached to every window they touch, mel-correct grid cells at 16 × 4, 32 × 8 and 63 × 16, per-box SNR, and per-window overlap type (none / same class / time only / time and frequency).
6. `noise-bank`, `mine-noise` — background windows with level and type, plus rain / insect candidates from Perch logits on unboxed IEN windows, for listening.
7. `verify-grid` — pushes test tones and a click through Perch to confirm the mel formula and frame hop before any box-to-cell mapping is trusted.
8. `extract` — one frozen Perch 2.0 ONNX pass; pooled embedding, logits and (for boxed and training windows) the spatial map in float16 HDF5. Resumable.
9. `synth` — mixtures from training-split crops only, band-pass filtered to their box, faded, scaled to a target band SNR, placed to hit a chosen overlap type, with exact boxes and grid cells.
10. `qc` — leakage checks, strata table, and spectrograms with boxes and the Perch grid drawn on top.

**Checks I ran.** The SNR estimator recovers known band SNRs of 0, 6 and 12 dB as −0.7, 5.4 and 11.6 dB. Box overlays line up after resampling a 48 kHz stereo file.

**Added for the overlap novelty.** Every window now records polyphony (most species calling at once), its taxon mix and a cross-taxon flag, and every box carries genus, family and class. `synth` mixes 1–5 distinct species, forces cross-taxon mixes in half of them and muffles 30% of calls to mimic distant callers. Two new stages: `pairs` (two real training windows summed, union labels) and `rank-annotation` (about 1 h of held-out windows to label fully). Splits, caching and Perch extraction are unchanged.

**Compute.** About 70,000 IEN windows; the ONNX pass is a few hours on a CPU. Spatial maps for every window would be \~14 GB, so by default they are stored only where boxes or training use them. The multi-scale features are taken on the fly from the PyTorch port during training.

**Next steps for the team.**

- [ ] Download IEN Type A, Type B and background from Zenodo into `data/raw/`
- [ ] Download `perch_v2.onnx` from Hugging Face (justinchuby/Perch-onnx) into `models/`
- [ ] Run `inspect`, fix `config.yaml`, then run the stages in order
- [ ] Pick held-out states from the per-state table
- [ ] Listen to 50 background and 100 mined-noise windows; drop any with calls
- [ ] Choose and start annotating the 2–4 h exhaustive test set
- [ ] Ask the IEN authors whether contributors used BirdNET to find calls

## Evaluation, ablations and timeline

Every number is reported per stratum: noise type, SNR bin (<0, 0–6, 6–12, >12 dB), overlap type, taxon (bird, frog, insect, mammal) and region (in-region test vs held-out states).

| Question | Metric | Test set |
| --- | --- | --- |
| Ranking and few-shot quality | cmAP, AUROC at 1 / 5 / 16 examples per class | IEN test + test\_region |
| Detection under noise and overlap | Event-level F1, false positives per hour at fixed recall | Own exhaustive set only |
| Missed calls (H1) | Recall at fixed precision | Own exhaustive set |
| Unseen species (H2) | Accuracy of the deepest correct rank; AUROC known vs unknown | Species unseen in train |
| Calibration (H4) | Expected calibration error by noise type | Separate validated subset, never the test set |

**Baselines.** BirdNET v2.4; Perch 2.0 pretrained head; Perch 2.0 linear probe; region pooling on the 16 × 4 map (the earlier plan's method); BirdCODE for birds.

**Ablations.** Unboxed-as-negative vs loss masking vs our contributor-aware PU loss; with vs without genus-level labels; single-scale vs multi-scale head; with vs without synthetic mixtures; with vs without Type B bags.

**Twelve weeks.**

1. Weeks 1–2: download, run the pipeline, baselines on IEN, start exhaustive annotation.
2. Weeks 3–4: multi-scale head with plain BCE; synthetic mixtures; first stratified table.
3. Weeks 5–7: contributor-aware PU loss and taxonomy-aware partial labels (core result, H1–H2).
4. Weeks 8–9: open-set evaluation, multi-scale vs pooling (H3), ablations.
5. Weeks 10–11: noise-conditioned calibration (H4), region-transfer test.
6. Week 12: write-up.

Minimum viable version: frozen Perch + single-scale head, the PU loss vs naive negatives, evaluated on the exhaustive set. That alone answers H1, which is the paper's headline.

## Publishing vs selling

Publishing is clear; selling needs a licence decision first. IEN is non-commercial (CC-BY-NC, per the PDFs and the [IEN call for data](https://wildlabs.net/node/23031)), so a model trained on it cannot be sold without the IEN team's permission. This is not legal advice; check the Zenodo licence text.

- **Publish:** the method and benchmark fit ICASSP or Interspeech (method), the DCASE workshop (detection), or Ecological Informatics / Methods in Ecology and Evolution (applied, with the occupancy angle). Coordinate with the IEN authors; they may welcome a first benchmark and co-authorship can help.
- **What is sellable without IEN:** the training method itself, which works on any crowd-sourced labels, and a deployment pipeline for forest departments and NGOs. A commercial model would be trained on licensed data: your own recordings, contributors who agree to commercial terms, or a licence from IEN.
- **Product hook:** rank-adaptive open-set output ("unknown Rhacophorid frog, review") is what field users need, because a confident wrong species is worse than an honest genus.
