# More Ways to Add Novelty to the Overlap / Separation Idea

Builds on `03_Overlap_Separation_Prior_Work.md` (G1 benchmark, G2 taxon-queried extraction, G3 separation head-to-head). Drafted Nov 7, 2026. Prior-art checks are from quick web searches, so "not found" means *we didn't find it*, not *it doesn't exist*.

## Summary table

| # | Angle | Novelty | Practical value | Cost | Closest prior work |
|---|---|---|---|---|---|
| **A** | Realism-calibrated synthetic mixtures | High | High | Low–Med | ForestIR propagation sim (for localisation); synthetic PAM soundscapes 2025 |
| **B** | Perch-guided separation loss | Med–High | Med | High | Semantic MixIT (AudioSet classifier), 2021 |
| **C** | Counting callers / chorus density | Med | High | Med | **BioDCASE 2026 Task 6 Bird Counting** (benchmark exists) |
| **D** | Open-set "unknown caller" discovery from separated streams | High | High (India) | Med | Open-set *individual* ID (2024); nothing found for species on separated streams |
| **E** | Multi-species diarization across windows | Med–High | Med | Med–High | Sperm-whale diarization (Interspeech 2026) |
| **F** | Isolated stems as listenable evidence: a reviewer-time study | Med | **Very high** | Low | Nothing found that measures it |
| **G** | Acoustic niche partitioning from separated stems | Med (ecology) | Med | Low once separation works | Removing non-avian sounds improves acoustic indices (Avian Research 2026) |
| **H** | Hallucination check for separators | Med | High | Low | Mixture-constrained max pooling (2026) |

---

## A — Realism-calibrated synthetic mixtures ⭐ recommended
**Problem:** every synthetic overlap benchmark (PolyBirdMix, OZF-Synthetic, ours) picks SNR, overlap rate and call density by hand. Nobody shows that the synthetic data *looks like* real field audio, and the synthetic-to-real gap is the main known risk.

**Idea:**
1. **Measure real statistics** from IEN Type A and the exhaustive set: SNR distribution, calls per window, overlap rate per taxon pair, time of day, spectral tilt (a proxy for caller distance).
2. **Physically informed mixing:** distance-dependent attenuation, frequency-dependent air absorption (ISO 9613-1: distant calls lose high frequencies), and forest-like reverberation, instead of pasting calls at a chosen dB level. A 2026 localisation paper simulates forest propagation this way ([ForestIR, arXiv 2608.08911](https://arxiv.org/pdf/2608.08911)); nobody has used it for overlap or separation training data.
3. **Quantify realism:** Fréchet distance between Perch 2.0 embeddings of synthetic and real windows ("Perch-FAD"), per stratum.
4. **Key result:** show that a *lower* Perch-FAD predicts *better* transfer to the real exhaustive test set across mixture recipes (naive vs calibrated vs physics). This turns "synthetic data helps" into "here is how to tell in advance whether it will".

**Why it's useful:** anyone building synthetic training data (companies included) gets a cheap check before training. **Cost:** mostly signal processing plus cached embeddings; no big training.

## B — Perch-guided separation (foundation model as critic)
Fine-tune a separator (start from Bird MixIT) with extra losses computed by **frozen Perch 2.0** on each output channel:
- each channel should be confidently **one** species or one noise type (low entropy or one-hot);
- the union of channel predictions should match the mixture's prediction (no hallucinated species; links to H);
- stem embeddings should match the true stem embeddings on synthetic data.

**Prior work:** [Semantic MixIT (arXiv 2106.00847)](https://arxiv.org/pdf/2106.00847) and [classifier-guided universal separation (arXiv 1911.07951)](https://arxiv.org/pdf/1911.07951) used generic AudioSet classifiers. Using a **bioacoustic foundation model at species level** to steer separation on unlabelled tropical soundscapes was not found.
**Note:** this overlaps with G2 (taxon-queried extraction). Pick one as the main deep-learning method; B is the better choice if we want to use the unlabelled Western Ghats soundscapes.

## C — Counting how many are calling
Ecologists want abundance, not just presence. Estimate the number of **individuals** (same species) and **sources** (all species) per window and per minute, e.g. a frog chorus or a dawn bird chorus.
- **A benchmark exists:** [BioDCASE 2026 Task 6, Bird Counting](https://biodcase.github.io/challenge2026/task6). Report on it so our results can be compared externally.
- **Our angle:** multi-taxa counting (anuran choruses are central in Indian monsoon PAM), and separated stems (G3) as input. Cheap version: regress polyphony from Perch spatial maps on synthetic data, then check against the exhaustive set (where every call is boxed, so the true count is known).

## D — Open-set "unknown caller" discovery ⭐ recommended
India has many under-recorded species, and IEN itself has 3.5% of boxes not identified to species. After separation (or slot decomposition), each stream gets a species prediction **or** an "unknown" flag when its embedding is far from every known class prototype. Unknown streams across many recordings are clustered, and each cluster goes to an expert as one item to identify.
- **Prior work:** open-set recognition of *individual* animals ([bioRxiv 2024](https://www.biorxiv.org/content/10.1101/2024.12.18.629284.full.pdf)); source-clustering for *richness* counts (bioRxiv Oct 2026). Discovering **unknown species from separated streams of overlapping soundscapes** was not found.
- **Evaluation:** hold out some species entirely during training (leave-classes-out) and measure how many are recovered as clean "unknown" clusters, and how few known species get wrongly flagged.
- **Why it's useful:** turns the detector into a tool for finding what's missing from a site's species list, which matters for surveys in poorly documented regions.

## E — Multi-species diarization ("who called when" across a minute)
5 s windows break a calling bout into pieces. Link separated streams across consecutive windows into **tracks** (one per caller), as speaker diarization does for people. Gives call rates per individual, supports C (counting) and D (an unknown caller seen 20 times is more credible). Prior: [sperm-whale diarization, Interspeech 2026](https://cian.lis-lab.fr/pub/giraudet/Whale_Speaker_Diarization_interspeech2026_Berkenbaumetal_infinalreview.pdf); multi-species soundscape diarization not found. Stretch goal.

## F — Isolated stems as listenable evidence: a reviewer-time study ⭐ recommended (cheap)
Separation is usually judged by SI-SDR or classification. But in practice its biggest payoff may be for the **human verifier**: hearing the isolated call instead of the messy mixture should make confirming a detection faster and more accurate.
- **Small user study:** 4–6 group members verify ~60 detections each, half with mixture audio only, half with mixture + isolated stem (counterbalanced). Measure seconds per decision and accuracy against the exhaustive labels.
- No published measurement of this was found. It is cheap, and it is exactly the number a platform vendor (Arbimon, Kaleidoscope) would care about. Ties to v2 P4 (review queue).

## G — Acoustic niche partitioning (ecology result)
Use separated stems to measure how taxa share time and frequency at each site and season (monsoon vs dry), testing the acoustic niche hypothesis on Indian data. A 2026 *Avian Research* study found that removing non-avian sounds makes acoustic indices track bird activity better. Low extra cost once separation works; good "science" section for the report.

## H — Separator hallucination check
Separators can produce calls that are not in the mixture; [Wang et al. 2026](https://arxiv.org/abs/2607.03221) showed this inflates false positives. Add cheap checks: stems must sum back to the mixture (remix error), and a stem's species must be plausible from the mixture embedding. Feed the check into v2 P3 (FDR-controlled lists). Small but makes the system trustworthy.

---

## What to pick (semester-sized)

Too many add-ons will sink the project. Recommended final scope:

| Role | Pick |
|---|---|
| Benchmark contribution | **G1** (Indian multi-taxa overlap benchmark + real test set) **made credible by A** (realism-calibrated mixing + Perch-FAD) |
| Main deep-learning method | **G2** (taxon-queried extraction) **or B** (Perch-guided separation). Choose one in week 2 |
| Practical / user-facing | **D** (unknown-caller discovery) + **F** (reviewer-time study) |
| External comparability | Report on **PolyBirdMix** and **BioDCASE 2026 counting (C)** if time allows |
| Stretch | E, G, H |

**One-line pitch with these added:**
> A realism-calibrated, multi-taxa overlap benchmark for Indian soundscapes, a foundation-model-guided separator that isolates each caller (including ones it has never seen, flagged for discovery), and evidence that isolated calls cut expert verification time.
