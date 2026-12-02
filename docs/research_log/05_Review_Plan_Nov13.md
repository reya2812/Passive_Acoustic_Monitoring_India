# Next review: Nov 13, 2026. My scope and the team plan

Noted Nov 10, 2026. Source: the team's "Complete execution plan from zero to the next review" (pasted in chat).

## My job in the team
1. **Baseline 1:** frozen Perch 2.0 on original (non-augmented) IEN data
   - (a) Perch's own classifier logits vs IEN labels
   - (b) simple head (logistic regression first) on frozen 1536-d embeddings
2. **Baseline 2:** same frozen Perch + **identical** head, trained on original + synthetic overlap mixtures (2-source first, then 3). Only the training data changes.
3. **Problems found + our methods + how we fix them:** failure analysis (taxon, species, overlap, noise, confidence, temporal, unseen species) and a mitigation table (proposed experiments, not claims).

Work starts from the team's **GitHub repo** (link to come). Use its staged pipeline (`inspect`, `index`, `splits`, `cache`, `windows`, `noise-bank`, `verify-grid`, `extract`, `mine-noise`, `synth`, `qc`); don't build parallel scripts.

## Rules from the plan that the baselines must follow
- Contributor-level train/val/test split (~70/15/15, adjusted so taxa are covered); no recording or window crosses splits; split file fixed.
- Unannotated ≠ negative. Use only valid positive/negative supervision.
- Synthetic mixtures only from training recordings; **test = real audio only**, including naturally overlapping recordings.
- Baseline 1 vs 2: same backbone, head, hyperparameters, splits, metrics. Repeat over several seeds if compute allows; report mean ± spread.
- Every mixture saves seed, sources, offsets, gains, SNR, labels, config + code version, so it can be rebuilt exactly.
- Perch scores are not calibrated probabilities; tune thresholds on validation only.
- Metrics: precision / recall / F1 overall, per taxon, per species; confusion matrix; top-1/top-5 where valid; confidence analysis; overlap subset vs single-call subset (check augmentation doesn't hurt single calls).
- Weak (Type B) data: recording-level presence evaluation only.

## Comparison table to fill (Baseline 1 vs 2)
Overall F1 · Bird F1 · Frog F1 · Insect F1 · Mammal F1 · Overlap-subset F1 · Single-call-subset F1

## Already known from our preprocessing (steps 1–2, Nov 7) that affects the baselines
- **Join key:** zip file numbers differ from metadata; join on `state_date_hash`, not the full file name.
- **28% of Type A boxes (10,223, all frogs) have no frequency range** (time-only labels, 1–44,000 Hz placeholder). Fine for window-level labels; matters for anything frequency-based.
- **15% of boxes are nested** inside a larger same-species "bout" box. Fine for window presence; inflates call counts and overlap statistics.
- **6 recordings have misaligned timings** (boxes far past the file end); all their boxes are dropped.
- 92 recordings below 32 kHz (no content up to 16 kHz); 31 ultrasonic-recorder files.
- Classes: 362 species-level `usageKey`s in Type A, 230 with ≥ 10 boxes. Groups: birds 19k boxes, frogs 16k, mammals 0.9k, insects 0.45k; **reptiles essentially absent** (1 box).
- Type A labels are not exhaustive (unboxed calls seen in spectrograms), so window-level false positives on Type A are overestimates.
- Zenodo records used: Type A 23337378, Type B 23278356, Background 23319709 (Oct 2026, CC BY-NC 4.0). The plan links older record IDs (18743214, 18927866, 18928201); **check with the team which version the repo expects.**
- The plan says "normalise according to Perch input"; our preprocessing plan says no per-file loudness normalisation (it preserves SNR strata). Perch does its own frontend, so the two don't conflict if we just feed raw 32 kHz mono. **Confirm with the repo.**

## Deadline checklist (my part)
- [ ] Repo set up, data in the repo's expected layout
- [ ] Perch 2.0 checkpoint verified (version, 5 s @ 32 kHz, 1536-d, logits)
- [ ] Windows + label mapping + contributor splits (or reuse the repo's)
- [ ] Embeddings + logits cached
- [ ] Baseline 1a (Perch logits) + 1b (logistic regression) metrics
- [ ] Two-source mixing pipeline with full metadata
- [ ] Baseline 2 trained and evaluated on the same real test set
- [ ] Comparison table + overlap/single-call subsets
- [ ] Failure analysis sheet with audio/spectrogram examples
- [ ] Mitigation table
