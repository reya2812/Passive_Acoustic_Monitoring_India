# 44 — Two ideas from the Hopping et al. preprint, aimed at overlapping calls (plan, written before any result)

Written 2026-11-27.

Source: Hopping et al., "Unsupervised source separation and clustering of soundscape recordings predicts avian richness in hyperdiverse systems", bioRxiv, posted 2026-10-19.
- It uses Amazon data (not ours) and counts species rather than naming them, so it does not solve our task.
- Two of its points bear on our unsolved problem: no method so far raises co-occurring-species recall (CSR).

Nothing here changes the splits, the Perch ONNX, the stored audio or val/test. Nothing is pushed to the team repo.

## Test 1 — does Perch 2.0 push down one species when another sings at the same time?

**Why:** the paper notes that Perch 2.0 is trained with a softmax over ~15,000 classes, so co-occurring birds compete for one probability. They call this a "simultaneous singing penalty". If true on our data, it explains why CSR never improves when we use whole-clip Perch, and why isolating each call helps.

**Design (a controlled mixing test, train recordings only, no test data):**
- **A** = a train window with exactly one labelled species. That species is a bird mapped in both Perch and BirdNET, with ≥ 1 call-level box.
- **B** = a train window with exactly one labelled bird species, different from A's, from a different recording.
- **E** = a train window with no labelled boxes ("empty"), from a different recording than A.
- 1,500 (A, B, E) triplets, seed 1404.
- Mixtures: A + B and A + E (plain sum of the audio, no level changes). E controls for "more sound was added" without another labelled species.
- Score A's species in A, A + B and A + E with:
  - **Perch 2.0** (vocab-mapped logit, as used everywhere);
  - **BirdNET v2.4** as the control. BirdNET's output is trained per class (sigmoid), so there is no shared softmax.
- Measures, per model, all standardised by the SD of the score on A alone, so the two models are comparable:
  - Δ_B = s(A + B) − s(A) and Δ_E = s(A + E) − s(A);
  - **penalty = Δ_B − Δ_E** (the drop caused by another species beyond the drop caused by added sound).
- Mean over triplets, 95% CI by bootstrap over A's recordings (500, seed 1404).
- **Rule**:
  - **PENALTY SUPPORTED**: Perch's penalty is < 0 with CI upper bound < 0, **and** it is more negative than BirdNET's (CI of the difference excludes 0).
  - **PERCH PENALISED, NOT SPECIFIC**: both models show a penalty < 0, with no clear difference.
  - **NOT SUPPORTED**: Perch's CI includes 0.

## Test 2 — sound-separation branch (bird MixIT, 8 channels) with the paper's noise-channel filter

**Why:** doc 27 tried MixIT only as "max over 8 channels", without noise filtering and without learned weights (too slow on the Mac). It hurt CSR (−0.046). The paper drops noise channels first, and our learned-weights setup is where per-call branches work.

**Design:**
- Each 5 s window: 32 → 22.05 kHz, separated by bird MixIT (8 sources), each channel back to 32 kHz (doc 27 code).
- **Noise filter (fixed now, following the paper's three rules)**. A channel is noise if any of these hold:
  1. **silent**: channel RMS < 25 dB below the mixture RMS;
  2. **broadband**: mean spectral flatness > 0.4 (STFT 1024 / hop 320, power spectrum);
  3. **tonal insect**: ≥ 50% of the channel's energy in one 250 Hz band, and that band holds the loudest bin in ≥ 90% of frames.
- Every remaining ("active") channel is passed through Perch. MXmax / MXmean = max / mean over active channels of the vocab-mapped logits. A window with no active channel falls back to P.
- Same windows and fit as docs 31/36:
  - per species `s = a·P + c·H + d·MXmax + e·MXmean + b`, weights ≥ 0;
  - shrunk to taxon weights, fit on `train_fit`, λ on val;
  - compared with the NONE refit control.
- **Rule** (filtered branch, minus NONE):
  - **KEEP (overlap)**: CSR ≥ +0.03 with CI lower bound > 0, and test cmAP ≥ −0.01, and Jharkhand ≥ −0.01.
  - **KEEP (ranking)**: test cmAP ≥ +0.02 with CI lower bound > 0, and Jharkhand ≥ −0.01 (doc 36 sizes).
  - **NOT YET**: neither holds.
- Also reported:
  - the same branch **without** the noise filter (all 8 channels), to show what the filter does;
  - the share of channels classed as each kind of noise.

## Not changed

Splits, the Perch ONNX, the audio and val/test (no augmentation) are unchanged. Both tests run on HPC CPUs, so they don't queue behind the one-GPU job.

## Files

- `src/b62_overlap_penalty.py` runs test 1.
- `src/b63_mixit_branch.py` computes the MixIT scores (kinds MXF = filtered, MX = all channels).
- `b47` gains the kinds MX / MXF.
- Results go to `results/overlap_penalty/` and `results/mixit_branch/`.
