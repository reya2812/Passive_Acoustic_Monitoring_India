# PAM India: Refined Proposal (v2), novelty that changes what users do

Supersedes the ranking in `01_Novelty_Proposal.md`. Drafted Nov 6, 2026.

## 0. Why v1 needed refining

v1 asked "what would a reviewer call novel?". v2 asks **"what would make an organisation running acoustic recorders in India do its job differently?"** Those organisations are forest departments, WII / SACON / NCF-type research groups, environmental-impact consultancies (wind, solar, highways, mines) and platform vendors such as Arbimon / Rainforest Connection, Wildlife Acoustics (Kaleidoscope) and BirdNET-based tools.

### What these users actually struggle with

| Pain point | What they do today | Cost |
|---|---|---|
| **Terabytes of audio, a few hours of expert time** | Listen to the top-scoring clips, species by species | Expert hours are the real bottleneck, not GPU |
| **Weather hides animals.** Monsoon rain and insect chorus mask calls | Ignore it, or throw away rainy days by hand | Species look absent when they were just inaudible, so occupancy and trend estimates are **biased** |
| **False positives in reports** | Pick one global score threshold, then manually re-check | Reports to regulators or donors can't state an error rate |
| **Window-level scores ≠ the deliverable** | Aggregate 5 s scores into "species present at site X this week" by hand | Nobody measures accuracy at the level the report is written |

### What the literature check showed (Nov 2026)

| v1 idea | Prior work found | Verdict |
|---|---|---|
| N1 slot disentanglement | AudioSlots (2023, speech, proof of concept); compositional audio representation learning (2024); MixIT separation then classify for birds (Google; BirdCLEF 2023). **None on frozen bioacoustic embeddings** | Still novel, but a **method-paper** novelty; users don't care about slots, only whether overlapping species get found |
| N2 SNR psychometric curves | Nothing found that fits detection-vs-SNR curves for bird classifiers | Novel, **and** it is the bridge to the occupancy problem (see P2) |
| N5 conformal | Schwinger et al. 2026 (ICAART, arXiv 2511.08261) benchmark calibration of Perch v2 etc. with Platt scaling, not conformal; BIOMON (EU) uses conformal for richness intervals | Prediction *sets* are a weak sell; **controlled false-discovery rate on reported detections** is what users need |
| Few-shot rare species (E6) | Perch's "agile modelling" / Hoplite tooling already does few-shot custom classifiers with active learning | **Do not claim** few-shot as novelty; use it as a baseline |
| Region pooling on Perch spatial map (E3) | Perch 2.0 has a prototype head on spatial embeddings; no box-supervised pooling found | Fine as a component, not a headline |

---

## 1. The refined thesis

> **From raw Indian soundscapes to a species list you can defend, with the least expert listening.**
> Three outputs a deployment actually needs: (1) a detector robust to monsoon noise and dense chorus, (2) a **per-recording "how much could we hear?" score** that corrects survey effort for noise, and (3) a **species list with a guaranteed false-discovery rate** plus a **review queue** that confirms it in the fewest minutes.

Every contribution is measured in the units the user reports in (species per site per period, expert minutes), not only window mAP.

---

## 2. Contributions, refined

### P1 — Noise- and overlap-robust detector (the engine)
*Merges v1 N3 + N4; N1 becomes an optional upgrade.*

- **Clean–noisy consistency (v1 N3)** with an SNR curriculum, built on the synthetic mixtures. Cheap and very likely to help under rain and chorus.
- **Mixed supervision (v1 N4):** strong boxes + weak bags + genus-level partial labels in one head. This uses the 3.5% of genus boxes the current plan drops.
- **Slot disentanglement (v1 N1): optional.** Only if the week-2 probe shows overlapping species are separable in the 16 × 4 map. If so, it is the "deep learning" highlight of the report.

**User-facing proof:** at the *recording / site-day* level, how many species present under heavy chorus or rain are recovered versus off-the-shelf Perch or BirdNET.

### P2 — Noise-aware detectability → corrected survey effort ⭐ the main practical novelty
*v1 N2 (SNR50 curves), turned into something ecologists plug in.*

1. **Fit psychometric curves:** P(detect | species, noise type, SNR) for the detector, from the diagnostic mixtures built only from the test split, and **validated against the real exhaustive set**.
2. **Estimate the conditions of every new window from the audio alone:** noise type from Perch's non-bird logits plus a small noise classifier trained on the noise bank; background level from RMS / noise-floor estimation.
3. **Output per window:** "if species *s* had called here at a typical level, we'd have caught it with probability *p*". Summed over a site-day, this gives **effective survey effort**.
4. **Use it:** feed *p* as a detection covariate into a standard occupancy model (`unmarked` in R, or a simple Bayesian model in Python).

**The result that matters to users:** naive "detected / not detected" understates presence in the monsoon; the effort-corrected estimate does not. Show this on held-out IEN files, where file-level species lists act as presence ground truth.

**Why companies and agencies would use it:** it turns "the detector missed it" from a hidden bias into a measured, reportable quantity, and needs no change to their recorders or classifiers. It wraps any detector, including BirdNET.

**Novelty:** occupancy models with weather covariates exist, but using **the classifier's own measured, species-specific psychometric curve, estimated from the audio itself, as the detection model** is not something we found.

### P3 — Species lists with a guaranteed false-discovery rate (FDR) ⭐
*Replaces v1 N5 prediction sets.*

- For each site-period, report detected species such that, **with high probability, at most α (e.g. 10%) are false**. Use conformal p-values from a held-out calibration split plus Benjamini–Hochberg (conformal selection).
- **Noise-conditional (Mondrian) version:** the guarantee holds *within* each noise type, so the list doesn't quietly fill with errors on rainy days.
- Contrast with what users do now: one global threshold, with a false-positive rate that varies by noise type and is unknown. Schwinger et al. 2026 showed calibration varies a lot across datasets and classes, which is exactly why a per-condition guarantee is needed.

**Why companies would use it:** an impact-assessment report or forest-department census can state "≤ 10% of listed species are expected to be false detections". That is defensible to a regulator in a way a mAP number isn't.

### P4 — Review queue: confirm the species list in the fewest expert minutes ⭐
- Problem: given a budget of *B* minutes, which clips should an expert listen to so that the most species get **confirmed** (or rejected)?
- Compare ranking policies: top-score per species (today's practice); uncertainty-first; **P2-weighted** (skip windows where detectability was near zero); diversity across sites and times.
- **Metric:** confirmed species-list recall versus minutes listened. Simulate on the exhaustive set and Type A, where truth is known, so no new annotation is needed.

**Why companies would use it:** this is exactly the validation workflow in Arbimon and Kaleidoscope, and the number it improves is paid expert time.

### Stretch (only if ahead of schedule)
- **Edge noise gate:** distil P2's noise/detectability estimator into a tiny model that runs on a Raspberry Pi / AudioMoth-class device, to tag or skip rain-saturated recording at the source.
- **Contributor/device shift:** IEN is crowd-sourced; report how much performance varies by recordist, as a warning to anyone mixing phone and recorder data.

---

## 3. What we deliberately drop or demote

| Dropped / demoted | Reason |
|---|---|
| Few-shot rare species as a contribution | Perch agile modelling already covers it; keep as a baseline only |
| Prediction sets (v1 N5) | Users report lists, not sets; FDR control (P3) is the useful version |
| Slot disentanglement as the headline | Kept as optional; risky (4 frequency cells) and not what users measure |
| Metadata priors, test-time adaptation | Not core to the thesis; revisit only if time remains |

---

## 4. Evaluation: the user's units, not only ours

| Level | Metric | Ground truth from |
|---|---|---|
| Window | mAP, per noise / overlap / SNR stratum (as planned) | Exhaustive test set |
| Detector robustness | SNR50 + slope per species × noise type | Test-split diagnostic mixtures, checked against the exhaustive set |
| Recording / site-day | Species-list precision / recall; realised FDR vs the target α | Exhaustive set; Type A/B file-level species lists (recall only, since absences are incomplete) |
| Ecology | Naive vs effort-corrected occupancy, monsoon vs dry | Held-out IEN files grouped by site and season |
| Workflow | Confirmed species vs expert minutes | Simulated review on labelled data |

**Honest limitation to state up front:** 2–4 h of exhaustive annotation is enough for window-level and FDR checks, but thin for site-level occupancy. P2's occupancy demo will therefore rely on IEN file-level lists, and we should say so.

---

## 5. Changes to the preprocessing plan (updates v1 §5)

Still needed from v1: **S8** (store mixture components), **S10** (test-split diagnostic mixtures), **A9′** (keep genus boxes), **T7** (calibration split), and the SNR QC check. **S9** (per-component embeddings) is only needed if N1 goes ahead.

New for v2:

| Step | What | Why |
|---|---|---|
| **M1** | Keep `site_id`, `date`, `time_of_day`, `state` per window | P2/P3 aggregate to site-day; occupancy needs it |
| **M2** | Store a background-level estimate (noise-floor dBFS) for **every** window, not just noise-bank ones | P2 needs conditions for every window |
| **M3** | Store Perch's non-bird logits (rain, wind, insect, vehicle, speech) for every window | Free noise-type features for P2 |
| **M4** | Calibration split for P3 grouped by **site**, disjoint from training and test | Conformal guarantees need exchangeable, held-out data |
| **M5** | Record season (monsoon / non-monsoon) per file | Main stratum of the occupancy result |

---

## 6. Timeline (≈ 15 weeks, revised)

| Weeks | Work | Deliverable |
|---|---|---|
| 1–2 | Preprocessing + M1–M5; Perch extraction; week-2 separability probe (go/no-go on N1) | Tables, cached features, probe note |
| 3–4 | Baselines: Perch logits, BirdNET, linear / region heads; noise-condition estimator | Baseline table + noise classifier |
| 5–6 | Synthetic + diagnostic mixtures; first psychometric curves | SNR50 figure |
| 5–9 | Exhaustive annotation in parallel (~1 h audio / week across group) | Real test set |
| 7–9 | P1 (consistency + mixed supervision; N1 if go) | Ablation table |
| 10 | P2 detectability → occupancy demo | Naive vs corrected occupancy figure |
| 11 | P3 conformal FDR lists; P4 review simulation | Realised-FDR table; minutes-vs-species curve |
| 12–13 | Full evaluation on exhaustive set; validate synthetic curves on real audio | Final results |
| 14–15 | Write-up; small CLI / notebook that takes a folder of audio and outputs an FDR-controlled species list + effort report | Report + usable tool |

The last deliverable matters: a tool someone can point at a folder of recordings is what makes this "used", not just published.

---

## 7. Validate "would they use it" early (week 1–3, ~2 hours total)

Send 3–5 people a one-paragraph description of P2–P4 and ask which they'd use and what format they need: IEN authors (Ramesh et al.), someone at WII / NCF / SACON, an EIA consultant if anyone has a contact, and a forest-department PAM user. If none of them cares about one of P2–P4, drop it before building it.
