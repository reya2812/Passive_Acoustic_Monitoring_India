# PAM India: Adding Novelty Beyond the Current Plan

Companion to *PAM India Dataset Preprocessing Plan* (Nov 5, 2026). Drafted Nov 6, 2026.

## 1. What the project already contributes

Reading the preprocessing plan, the project as it stands has these contributions:

| # | Existing contribution | How novel is it alone? |
|---|---|---|
| E1 | Leakage-free, contributor × region splits over IEN Type A/B | Good practice, not a contribution reviewers reward |
| E2 | Exhaustively labelled Indian test set (2–4 h), stratified by noise type, SNR and overlap | **Real contribution** (a dataset nobody else has) |
| E3 | Box-to-cell region pooling on the Perch 2.0 spatial map (16 × 4 × 1536) | Moderate. Region pooling on frozen maps is known in vision; less so in bioacoustics |
| E4 | Synthetic mixtures with controlled noise / SNR / overlap (training only) | Known recipe (Voxaboxen, DeepForestSound) applied to a new region |
| E5 | Noise-type-conditioned calibration | Moderate |
| E6 | Few-shot rare species; Western Ghats → central India / Himalaya transfer | Mostly an evaluation setting, not a method |

**Diagnosis:** the project is strong on *data and evaluation* but thin on *method*. Right now the honest headline is "a clean benchmark + a linear/region head on frozen Perch". To make it a semester-long deep learning project with a defensible novelty claim, we need **one method that targets the research question (noise and overlap) directly** and **one evaluation idea that nobody else reports**. Everything below keeps Perch frozen and reuses the cached embeddings (Principle 5), so compute stays at "train small heads on a laptop / one GPU".

---

## 2. Recommended novelty package (ranked)

### N1 — Slot-based overlap disentanglement on frozen Perch maps ⭐ headline method

**Idea.** When two animals call at the same time, a pooled Perch embedding is a blur of both. Instead of separating *waveforms* (expensive, and the separated audio is out of Perch's distribution), separate in *embedding space*: a small slot-attention module reads the 16 × 4 × 1536 spatial map and outputs K slots (K ≈ 4), each meant to represent one sound source (one call, or the background).

**Why the synthetic mixtures make this possible.** For every mixture we build in section 7 we already know its components: call crop A, call crop B, background. Run each component through Perch on its own and we get a **target embedding per source for free**. Training loss:

- Hungarian-match slots to component embeddings; cosine / MSE loss on matched pairs (the "disentanglement" loss)
- Species classification loss on each matched slot (from the frozen-head logits or a shared linear head)
- Plus a "background slot" that should match the noise-bank window's embedding

On real data (no component targets) the same model is trained with only the classification loss: strong boxes on Type A, MIL bag loss on Type B.

**Why it is novel.** Voxaboxen handles overlap with a detection head trained end-to-end; separation-then-classify pipelines work on waveforms (MixIT-style). Learning to **decompose a frozen bioacoustic foundation model's spatial embedding into per-source embeddings, supervised by synthetic component embeddings**, is, as far as we know, not done. It also answers our own research question (overlap) directly, and reviewers can see it in the **time-and-frequency overlap** stratum of our own test set.

**Risk to check in week 1.** The frequency axis has only **4 cells** over 60 Hz–16 kHz. Two birds in the same mel band fall in the same cell. Mitigation: (a) the 1536 channels per cell still carry a lot, and slots attend over cells *and* channels; (b) report results split by "time-only" and "time-and-frequency" overlap so the limit is visible, not hidden; (c) ablate against plain region pooling (E3) so the gain is measured honestly.

**Baselines:** pooled embedding + linear head; region pooling (E3); attention-MIL pooling; Perch logits off-the-shelf.

---

### N2 — Psychometric SNR curves: "SNR50" as a robustness metric ⭐ headline evaluation

**Idea.** Borrow from psychoacoustics. For each model × species × noise type, plot detection rate against SNR and fit a logistic psychometric function. Report:

- **SNR50**: the SNR at which recall falls to 50% (lower = more robust)
- **Slope**: how abruptly the model collapses as noise rises

**Why it is novel.** Everyone (BirdCLEF, BirdSet, Metcalf et al. 2026) reports a single mAP, or at best accuracy "binned by SNR". A fitted curve gives one interpretable number per species per noise type that can be compared across models and regions ("Perch's SNR50 under monsoon rain is 9 dB worse than under traffic"). It turns E2's strata into a proper scientific measurement, and N1/N3 can be judged by how far they shift the curve left.

**Plan change this needs.** S7 says "never evaluate on mixtures". Keep that for headline numbers, but add a **separate diagnostic set**: mixtures built *only* from **test-split** calls and **test-split** noise windows, at a fixed SNR grid (−15, −10, … +15 dB). It is leak-free because nothing in it touches training, and it is clearly labelled as diagnostic. Then **validate** the synthetic curves against the real exhaustive set, using the SNR estimates from T3: if the synthetic SNR50 predicts the real per-bin recall, the diagnostic is trustworthy. That validation is itself a reportable result about the synthetic-to-real gap.

---

### N3 — Clean–noisy embedding consistency (denoising in embedding space)

**Idea.** For each synthetic mixture we also have the clean call crop. Add a loss that pulls the head's representation of *(call + noise at SNR s)* towards that of *(clean call)*, with an **SNR curriculum** (start at +15 dB, end at −10 dB). This is a cheap, frozen-backbone version of noise-invariant training.

Fits with N1 (it is the same "we know the components" trick) and is a natural ablation: N1 without the slot structure. Expected effect: SNR50 shifts left under rain and insect chorus, the conditions the hypotheses target.

---

### N4 — Mixed-granularity supervision: strong + weak + genus-level in one loss

The plan currently uses each label type separately and drops genus-level boxes from species training (A9, 3.5% of boxes). Combine all of them into one head:

- **Strong boxes (Type A):** supervise the attention map over spatial cells directly (attention should be high inside the box's cells, mapped via A15)
- **Weak labels (Type B, Xeno-canto):** attention-MIL bag loss, i.e. the window must contain the species somewhere
- **Genus-level boxes:** **partial-label loss over the GBIF taxonomy**: the target is "one of the species in this genus", so they supervise without inventing false classes

Novel angle: box-supervised attention combined with taxonomic partial labels on a frozen foundation model. It also uses data the current plan throws away.

---

### N5 — Noise-conditional conformal prediction (reliability)

Upgrade E5 (calibration) into a guarantee. Use **Mondrian (class-conditional) conformal prediction** with noise type as the conditioning group: for each window, output a *set* of species that is guaranteed to contain the true species with probability ≥ 90%, **separately for each noise type**. Report set size per noise type: under heavy rain the sets should grow. That is an honest "the model knows it is unsure" result, useful for ecologists deciding what to verify by ear.

Needs a calibration split that is separate from the exhaustive test set (T6 already says this). Cost: a few hundred lines of code, no training.

---

## 3. Stretch ideas (only if time remains)

| Idea | What it adds | Why it is a stretch |
|---|---|---|
| **Contributor noise model.** A learned confusion matrix per contributor (crowd-layer / Dawid–Skene) | Uses the crowd-sourced nature of IEN; 53 of 56 failed boxes were misidentifications | Needs enough boxes per contributor; may be sparse |
| **Metadata priors.** Learned p(species \| state, month, hour) fused with acoustic scores | Monsoon × species interactions; India-specific BirdNET-style filter | Risk of the prior memorising the split; must use group splits |
| **Test-time adaptation to a new region.** Re-estimate class prototypes / entropy-minimise the head on unlabelled target-region soundscapes | Turns the transfer setting (E6) into a method | Unstable without care; needs strict site hold-out |
| **Uncertainty-driven annotation.** Pick extra *training* windows to annotate by model disagreement | Better use of limited annotation hours | Must never be used to choose *test* windows |

**Not recommended for one semester:** fine-tuning Perch, diffusion-generated calls, waveform-level source separation. All three break "compute once, share everywhere" and eat the semester.

---

## 4. The resulting story (one paragraph for the proposal)

> Frozen bioacoustic foundation models fail most where Indian soundscapes are hardest: dense overlap, monsoon rain and insect chorus. We (i) release a leak-free, exhaustively labelled Indian test set stratified by noise type, SNR and overlap; (ii) introduce **psychometric SNR50** curves as a per-species, per-noise robustness measure, validated against real recordings; and (iii) propose **slot-based disentanglement of frozen Perch 2.0 spatial embeddings**, trained with component-level targets from synthetic mixtures and mixed strong / weak / taxonomic supervision on real data, with **noise-conditional conformal guarantees** on its outputs.

---

## 5. What changes in the preprocessing plan

| New step | Where | Why |
|---|---|---|
| **S8** Store, per mixture: component list (crop IDs, background ID, SNR, overlap type, offsets) | Section 7 | Needed to look up per-source target embeddings (N1, N3) |
| **S9** Run Perch on every crop *alone* (zero-padded to 5 s) and every background window *alone*; cache embeddings | Sections 7–8 | Targets for slot matching and consistency loss |
| **S10** Build the **diagnostic mixture set** from test-split calls + test-split noise on a fixed SNR grid; tag `source=synthetic_diag` | Section 7 | N2. Never used for training, tuning or calibration |
| **S11** Make mixtures on the fly from cached audio, *or* fix a seed list; the cache for 4 components × N mixtures can be large, so estimate storage like F6 | Section 8 | Storage |
| **A9′** Keep genus-level boxes with a `taxon_rank` + `genus_key` column instead of only flagging them | Section 1 | N4 partial labels |
| **T7** Carve a **calibration split** (held-out IEN files, not the exhaustive set) | Section 6 | N5 conformal |
| **QC** Check that mixture SNR computed from embeddings' source audio matches the requested SNR (±0.5 dB) | Section 9 | Catches scaling bugs that would ruin N2 |

---

## 6. Semester timeline (≈ 15 weeks)

| Weeks | Milestone | Deliverable |
|---|---|---|
| 1–2 | Preprocessing A1–A15, B1–B8; confirm Perch map shape (F3); **feasibility check for N1**: are two overlapping species separable in the 16 × 4 map? (linear probe on cells) | `windows.csv`, `boxes.csv`, `splits.csv`, go/no-go note on N1 |
| 3–4 | Noise bank (N, C steps); Perch extraction (F1–F6); baselines: Perch logits, pooled linear, region pooling | Baseline table on Type A val |
| 5–6 | Synthetic mixtures + S8–S11; diagnostic set; first SNR50 curves for baselines (N2) | First psychometric figure |
| 6–8 | Exhaustive annotation (T1–T5) runs **in parallel**, ~1 h of audio per week across the group | Real test set |
| 7–10 | N1 slot model; N3 consistency loss; N4 mixed supervision | Ablation table |
| 11 | N5 conformal; region transfer evaluation | Coverage / set-size per noise type |
| 12–13 | Full evaluation on the exhaustive set; validate synthetic SNR50 against real | Final results |
| 14–15 | Write-up, figures, code release | Report / paper draft |

**Go/no-go gates:** if the week-2 probe shows overlapping species are *not* separable in the spatial map, N1 is dropped and N4 + N3 become the method contribution. N2 and N5 survive either way.

---

## 7. Open questions for the group

1. Who owns which novelty? Suggested split: N1 (1–2 people), N2 + diagnostic set (1), N4 + N5 (1), annotation shared by everyone.
2. Is the target a course report only, or a workshop paper (e.g. a bioacoustics / DCASE / ICASSP workshop)? This decides how much ablation depth N1 needs.
3. Is a GPU available for N1 training on cached maps? (Probably fine on one consumer GPU; maps for ~70k windows ≈ 14 GB float16.)
4. Do we have permission to release the exhaustive test set under IEN's licence terms?
