# Overlap & Separation: What Already Exists, and Where Our Gap Is

Question asked (Nov 7, 2026): *Can we build a synthetic dataset by combining calls (or use datasets that already contain overlaps) and claim as novelty that our model separates and distinguishes multiple animals plus external sounds? Is this already done? Are there benchmarks?*

**Short answer:** separating and classifying overlapping animal sounds **has been done**, for birds especially, and since July 2026 there is a large synthetic bird-overlap benchmark (PolyBirdMix) that is close to what we'd build. "Our model can separate overlapping animals" is **not novel on its own**. What is still open: multi-taxa (not only birds), Indian fauna and noise, real-world (not only synthetic) overlap evaluation, and whether separation actually helps the species list once false positives are counted.

---

## 1. Prior work on separating overlapping animal sounds

| Work | Year | What it does | Taxa | Supervision |
|---|---|---|---|---|
| Bird MixIT, Denton, Wisdom & Hershey ([arXiv 2110.03209](https://arxiv.org/abs/2110.03209)) | 2021 | Unsupervised separation of birdsong (MixIT); classify each separated channel, take the max | Birds | Unsupervised (mixtures of mixtures) |
| BioCPPNet, Bermant ([Sci. Rep. 2021](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8648737/)) | 2021 | U-Net separation of 2–3 overlapping callers | Macaques, dolphins, bats | Supervised synthetic mixtures |
| Dual-path tiny transformer ([Animals 2022](https://doaj.org/article/cf62ef39df9749b79a58994ccfe74326)) | 2022 | Time-domain mixed-species bird separation | Birds | Supervised |
| Species-specific birdsong isolation ([PMC 2024](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11426315/)) | 2024 | Site-specific supervised separation from mixed song + background; evaluated by classification | Birds | Supervised synthetic |
| Voxaboxen, Mahon et al. ([arXiv 2503.02389](https://arxiv.org/abs/2503.02389), NeurIPS 2025) | 2025 | **Detects** overlapping events with boxes (no separation) | Zebra finch + 7 others | Supervised |
| Mixture-constrained max pooling, Wang et al. ([arXiv 2607.03221](https://arxiv.org/abs/2607.03221)) | 2026 | Separation then classification; finds separation **adds false positives** for absent species and fixes it by clipping per-channel scores to the mixture's | Birds | MixIT-style synthetic |
| TUSS / U-Net bird extraction ([Forum Acusticum 2026](https://dael.euracoustics.org/confs/fa2026/data/articles/000685.pdf)) | 2026 | Prompt-controlled extraction fine-tuned for bird vocalisations; separate "Nature" and "Urban" background models | Birds (+ aircraft) | Supervised |
| Source-clustering, BirdMixIT + Perch 2.0 ([bioRxiv Oct 2026](https://www.biorxiv.org/content/10.64898/2026.10.13.758826v1.full)) | 2026 | Separate, embed each channel with Perch 2.0, cluster to estimate species richness | Birds (Amazon) | Unsupervised |
| DCASE 2025 Task 4 "S5" ([arXiv 2506.10676](https://arxiv.org/abs/2506.10676)) | 2025 | Joint separation + classification of ≤ 3 overlapping events; metric CA-SDRi | Household / urban sounds, **not animals** | Supervised synthetic |

**Takeaway:** separating birds from each other and from background, then classifying, is an established line of work with public models (Bird MixIT checkpoints). Separation alone won't carry a novelty claim.

## 2. Benchmarks and datasets with overlap

| Dataset / benchmark | Real or synthetic | Taxa | Per-source stems? | Overlap control | Notes |
|---|---|---|---|---|---|
| **PolyBirdMix** ([Zenodo, Jul 2026](https://zenodo.org/records/21327325)) | Synthetic | Birds (BirdSet regions: HSN, NES, PER, POW, SNE, SSW, UHH, XCM) | **Yes**, plus time–frequency bounds | Polyphony level, SNR, per-source level | **Closest to our idea.** Built for polyphony estimation, denoising and separation. No Indian region |
| Polyphonic BirdSet ([HF](https://huggingface.co/datasets/mcht67/Polyphonic-BirdSet)) | Synthetic | Birds | — | — | Earlier corpus from the same line; CC BY-NC |
| Voxaboxen OZF + OZF-Synthetic ([Zenodo](https://zenodo.org/records/15507508)) | Real (lab) + synthetic | Zebra finch | No | Overlap ratio 0.0–1.0 in synthetic sets | Detection benchmark; lab, not field |
| BirdSet soundscape test sets ([ICLR 2025](https://arxiv.org/abs/2403.10380)) | Real | Birds | No | Natural | Multi-label classification, not separation |
| NIPS4Bplus | Real | Birds + some insects/amphibians | No | Natural (> 20% of tagged sounds overlap) | Small, French/Spanish |
| BEANS | Real | Multi-taxa | No | — | Classification / detection tasks |
| DCASE 2025 Task 4 (S5) | Synthetic spatial | 18 non-animal classes | Yes | ≤ 3 events + noise | Defines the joint separate-and-classify **metric** we can borrow |

**There is no separation or overlap benchmark** for (a) **Indian / South Asian** soundscapes, (b) **multi-taxa** overlap (birds + frogs + insects + mammals together, which IEN covers), (c) noise typical of Indian PAM (monsoon rain, insect chorus, traffic and horns, human voices), or (d) a **real, exhaustively labelled, overlap-tagged** field test set to check whether synthetic gains transfer.

---

## 3. Where our novelty can still be

Ranked by how defensible and how useful it is.

### G1 — First multi-taxa, Indian overlap + noise benchmark, synthetic **and** real ⭐
- **Synthetic part ("IndiMix"):** mixtures of IEN Type A calls across **taxa** (bird + anuran + insect + mammal), not just birds, over Indian noise-bank backgrounds (rain, insect chorus, traffic, voices). Controlled factors: polyphony 1–4, overlap type (time-only / time-and-frequency), SNR, noise type. Store per-source stems + exact boxes.
- **Real part:** our exhaustive test set (already planned) with overlap type tagged on every window. This is the piece PolyBirdMix and OZF-Synthetic **lack**: a way to check synthetic results on real field overlap.
- **Positioning:** "PolyBirdMix for India, multi-taxa, with a real overlap test set." Run our models on PolyBirdMix too, so results can be compared with external ones.

### G2 — "Noise depends on who's asking": taxon-conditional separation
In a multi-taxa setting an insect chorus is **noise** to a bird survey and the **target** of an insect survey. Bird-only work (PolyBirdMix, TUSS Nature/Urban) treats everything non-bird as background.
- Train a **query-conditioned extractor**: the query is a taxon, or a species prototype built from a few Perch embeddings of example clips. "Give me only the frog", "give me only species X", "give me everything that isn't rain".
- Using **Perch 2.0 embeddings of a few examples as the query** makes it few-shot for rare Indian species. Our searches found generic prompt/text-queried extraction (CLAPSep, TUSS) but **no species- or taxon-queried extractor for animals**. Claim this only as "we did not find", not "first".

### G3 — Does separation actually help the deliverable? Separation-based vs separation-free, under one benchmark
Wang et al. 2026 showed separation finds more present species **but adds false positives**. Nobody has compared the three families head-to-head on the same field data with the species list as the outcome:
1. no separation (Perch + head, Voxaboxen-style boxes);
2. waveform separation then classify (Bird MixIT, fine-tuned on IndiMix);
3. embedding-space decomposition (our v1 N1 slots on Perch maps; no audio decoder, much cheaper).

Score them on species-list precision/recall and realised FDR (v2 P3), split by overlap and noise type. This connects directly to the practical v2 thesis.

---

## 4. How to build the synthetic set (practical recipe)

| Step | Detail |
|---|---|
| Source calls | IEN Type A **training-split** boxes, all taxa. Use the box's **frequency bounds as a soft time–frequency mask** to strip most of the crop's own background. IEN gives us frequency bounds; PolyBirdMix had to separate focal recordings first. Keep a "raw crop" variant too and compare (harmonics can fall outside a box) |
| Backgrounds | Training-split noise bank (IEN background + BirdCLEF rain / insect chorus), as in plan §3–4 |
| Tool | [Scaper](https://github.com/justinsalamon/scaper) (used for DCASE synthetic soundscapes) or our own mixer; record every event's onset, offset, frequency band, SNR, stem |
| Factors | polyphony ∈ {1, 2, 3, 4}; overlap ∈ {none, time-only, time+freq}; SNR ∈ −10…+20 dB; noise type; taxon mix (same taxon vs cross-taxon) |
| Outputs | mixture.wav, one stem per source, background stem, events.csv; Perch embeddings for the mixture **and** for each stem (targets for G3 option 3) |
| Splits | Train mixtures from train-split calls and noise only; diagnostic test mixtures from test-split calls and noise only; real test = exhaustive set |
| Size | ~20–50 k mixtures of 5 s, generated on the fly from cached stems to save disk |

**Reuse what exists:** Bird MixIT checkpoints (baseline separator), PolyBirdMix (external benchmark plus extra bird training stems, check licence), OZF-Synthetic (overlap-ratio sanity check), the DCASE S5 CA-SDRi metric.

## 5. Risks

- **Compute:** training a waveform separator at 32 kHz is the heaviest part of the project. Mitigation: fine-tune Bird MixIT rather than train from scratch; the embedding-space option (G3-3) needs no decoder.
- **Unclean stems:** IEN crops are field recordings, so "clean" stems still carry background. The box mask helps; report SI-SDR only on synthetic data and judge real data by species-list metrics.
- **Being scooped:** PolyBirdMix shows this area moves fast. The multi-taxa / India / real-overlap-test angle is our distinguishing feature; keep it central.

## 6. Recommendation

Do **not** pitch "our model separates overlapping animals". Pitch:

> **The first multi-taxa overlap-and-noise benchmark for Indian soundscapes, with a real exhaustively labelled test set, and a head-to-head of separation-free, waveform-separation and embedding-separation approaches judged on the species list a survey actually reports, including a few-shot taxon/species-queried extractor.**

This slots into v2: G1 extends the synthetic mixtures and exhaustive test set; G3 is the P1 detector comparison; G2 is the deep-learning-heavy method piece; v2's P2–P4 (effort correction, FDR lists, review queue) consume whichever detector wins.
