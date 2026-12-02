# Bat pilots: go / no-go plan before the viva

*Plan written 17 November 2026, **before** any run. Pass marks are fixed here and are not edited after results come in. Results will be added at the bottom.*

## Goal

In **at most 1.5 working days**, decide one of three outcomes:

| Outcome | Meaning | What goes in the viva / report |
|---|---|---|
| **AVOID** | Our data cannot support bat work | One paragraph: why bats score ≈ 0 (no train data, no Perch class, all bat recordings in test) and what data would fix it |
| **SMALL GO** | There is a usable bat signal, shown without training | A short, clearly labelled feasibility section plus a concrete future-work plan |
| **FULL-BAND GO** | As SMALL GO, and a bat detector runs on our machine | As SMALL GO, and the originals request becomes a priority with a ready-to-run pipeline |

This is a **feasibility check, not a contribution.** Nothing from these pilots changes the project system (LF-1 + calibration) or its reported numbers.

## What we have right now (checked, read-only)

- **31 ultrasonic test recordings** (originally 384 / 312.5 kHz), about 45 s each, **23.2 minutes in total**. We hold only the **32 kHz mono copies**, so everything above 16 kHz is gone.
- **8 of them have bat boxes:** 27 *Taphozous melanopogon* and 16 *Tadarida aegyptiaca* boxes, 4 recordings each. The boxes mark call sequences (median 0.1–0.5 s), not single pulses.
- **The other 23 have no boxes.** Their content is unknown, so they are not counted as negatives.
- **Negative control:** 121 non-ultrasonic test recordings (203.6 min). Bats are unlikely there but not impossible.
- **Cached Perch features** (embeddings and logits) exist for every 5 s window, so no new feature extraction is needed for P2.
- No full-band originals. The team request from doc 21 §7 is still open.

## Ground rules

1. **Test data is used only for measuring.** P2 trains a small probe on test windows, so it is labelled **exploratory**; its result is never used in the system.
2. **Every pass mark is fixed below**, and so is every detector setting used in deciding. Settings swept "for information" never decide.
3. **Hard time limits.** If a pilot overruns its limit because of setup problems, it counts as **FAIL**.
4. **Nothing changes in the frozen setup:**
   - the splits, the stored audio, `.venv312` and the team repo stay as they are;
   - BatDetect2 goes in its own venv (`.venv_bat`);
   - outputs go to `results/bat_pilots/`, code to `src/b33`–`b36`.

---

## P0: Is bat energy visible in our 32 kHz copies at all? (30 min)

**Question.** Inside the labelled bat boxes, is there more energy in the 11–16 kHz band than in the same recording outside the boxes?

**Method** (`src/b33_bat_p0_band_energy.py`):
1. Compute the STFT (1024-point FFT, 50% overlap) of each of the 8 labelled recordings.
2. Take the energy in **11–16 kHz**, in dB per frame. The band comes from published call frequencies and the box frequency range, and is fixed here.
3. For each recording, find the median band energy inside boxes minus the median outside.
4. Save 8 spectrogram figures, one per recording with boxes drawn, for the viva.

**Pass:** the inside-vs-outside difference is **≥ 3 dB in at least 6 of the 8 recordings.**

**It does not show:** that a detector can find bats, or that the energy is from bats rather than insects.

**If it fails:** **AVOID.** Stop all bat work; the copies don't carry a usable signal.

## P1: A label-free band-energy detector on the 32 kHz copies (2 h)

**Question.** Can a simple, untrained rule find bat sequences, and does it fire much less on recordings without bats?

**Method** (`src/b34_bat_p1_energy_detector.py`). All settings fixed here:
1. Band energy in 11–16 kHz per frame, as in P0.
2. **Per-recording threshold:** median + **6 dB**.
3. A detection is a run of frames above threshold lasting ≥ 20 ms. Detections less than 0.5 s apart are merged into one sequence.
4. Map detections onto the same 5 s windows the system uses.

**Metrics:**

| Metric | On |
|---|---|
| **Window recall:** share of bat-positive windows with ≥ 1 detection | The 8 labelled recordings |
| **Box recall:** share of the 43 boxes overlapped by a detection | The 8 labelled recordings |
| **Control firing rate:** share of windows with ≥ 1 detection | The 121 non-ultrasonic test recordings |
| Descriptive only: detections per minute | The 23 box-free ultrasonic recordings |

For information only (does not decide): thresholds +3 / +9 / +12 dB.

**Pass:** window recall **≥ 0.70** and control firing rate **≤ 0.20**.

**It does not show:** precision inside the bat recordings (labels may be incomplete), or species.

**Honest caveat:** the rule is hand-set. It shows the signal exists; it is not a model. Birds and insects at 11–16 kHz will set off false alarms, which is exactly what the control measures.

## P2: Do frozen Perch embeddings already separate bat windows? (2 h, exploratory)

**Question.** Does Perch put bat windows in a distinct region, even though it has no bat class?

**Method** (`src/b35_bat_p2_perch_probe.py`). Cached embeddings only.

| Probe | Data | Model | Evaluation |
|---|---|---|---|
| **Bat vs not-bat** | Bat-positive windows from the 8 labelled recordings vs all windows of the 121 control recordings. Unlabelled windows inside the 8 bat recordings are left out. | Standardised 1536-d embedding → logistic regression, L2 = 1.0 (fixed) | Leave-one-recording-out (each bat recording left out in turn, controls in 8 grouped folds); AUC from the pooled out-of-fold scores |
| **Species** | Bat windows only: 4 *Taphozous* vs 4 *Tadarida* recordings | Same | Leave-one-recording-out, pooled AUC |

**Also reported:** Perch's own **top 5 classes on bat windows** ("what does Perch think a bat is?"), a useful viva point.

**Pass:**
- **Bat presence:** AUC **≥ 0.85**.
- **Species:** AUC **≥ 0.80**. If species fails, we only ever claim "bat present", never which species.

**It does not show:** a trained bat classifier. The probe sees test recordings, so it measures separability, not deployment performance.

## P3: Does a real bat detector run here, and what does it find in band-limited audio? (3 h in total)

**P3a: setup (2 h hard limit).**
- Create `.venv_bat` and install `batdetect2` from PyPI.
- If PyTorch fails on the Intel Mac, try the unofficial ONNX export (licence CC BY-NC, fine for coursework).
- **Pass:** it processes one of our files end to end without errors.

**P3b: zero-shot on the 32 kHz copies (1 h).**
1. Resample the 8 labelled recordings and 20 control recordings to the detector's expected rate. Upsampling adds no information; it is just the input format.
2. Run detection only. Its UK species labels are ignored.
3. Merge call detections into sequences (gap < 0.5 s), then score window recall and control firing rate exactly as in P1, at the tool's **default** threshold.

**Pass:** window recall **≥ 0.50** and control firing rate **≤ 0.20**.

**Known risk (stated in advance):** BatDetect2 is built for ultrasonic audio. Its frequency range may start above much of our 11–16 kHz band, so it may find almost nothing. That would be a valid result ("needs the originals"), not a bug to tune around.

## P4: Contingent, only if the originals arrive before the viva

Covered by doc 21, F1 + F3:
1. Run BatDetect2 on the full-band originals; its detections become the reference.
2. Measure how much of that survives at 96, 48 and 32 kHz, on all 31 recordings.
3. Report recall on the 43 boxes as a secondary number.

Same 1-day limit. Not needed for the decision below.

---

## Decision (fixed now)

| P0 | P1 | P2 bat presence | P3b | → Decision |
|---|---|---|---|---|
| FAIL | any | any | any | **AVOID** |
| PASS | FAIL | FAIL | FAIL | **AVOID** (energy is there, but nothing usable finds it) |
| PASS | at least one of P1, P2, P3b passes | | | **SMALL GO** |
| PASS | at least one passes, **and** P3a passes | | | **FULL-BAND GO** (send the originals request as a priority; the pipeline is ready) |

**Extra rules:**
- Species claims are made only if P2 species passes, and always as "separable in 8 recordings", never as "classifies Indian bats".
- Whatever the outcome, these pilots add **no** bat scores to the system's cmAP or F1.

## Schedule (1.5 days at most)

| When | Pilot | Limit |
|---|---|---|
| Day 1, morning | P0 → P1 | 2.5 h |
| Day 1, afternoon | P2; P3a setup started alongside | 2 h + 2 h |
| Day 2, morning | P3b; decision; write results here | 2 h |
| Day 2, rest | One viva slide + one report paragraph for the outcome | — |
| Any time | Send the team the doc 21 §7 questions | 10 min |

## What to say in the viva for each outcome (drafted now, filled in with numbers later)

- **AVOID:** "Bats score near zero because the data has no training examples and Perch has no bat class; every ultrasonic recording is in test. We checked whether the 32 kHz copies carry a usable bat signal, and they don't. With the full-band originals and a separate bat split, the next step would be a zero-shot BatDetect2 transfer test."
- **SMALL GO:** "Without training, a [band-energy rule / Perch embedding probe / BatDetect2] finds X% of bat windows with a Y% firing rate on bat-free recordings. So the signal is there, even in 16 kHz-limited audio. This is a feasibility result on 8 recordings, not a bat classifier."
- **FULL-BAND GO:** as SMALL GO, plus: "The detector runs on our machine, so with the originals we can measure directly how much bat detection a bird-oriented 32 kHz recorder loses."

## Files (to be created)

| Pilot | Script | Output |
|---|---|---|
| P0 | `src/b33_bat_p0_band_energy.py` | `results/bat_pilots/p0.json`, `figs/` |
| P1 | `src/b34_bat_p1_energy_detector.py` | `results/bat_pilots/p1.json` |
| P2 | `src/b35_bat_p2_perch_probe.py` | `results/bat_pilots/p2.json` |
| P3 | `src/b36_bat_p3_batdetect2.py` (+ `.venv_bat`) | `results/bat_pilots/p3.json` |

## Results

*(added after the runs)*

*Run 17 November 2026. P0 ran with `src/b33_bat_p0_band_energy.py`, settings exactly as written above.*

### P0: FAIL (0 of 8 recordings)

| Recording | Species | Boxes | Band energy inside − outside the boxes (median, dB) |
|---|---|---|---|
| 00003_karnataka | *Tadarida* | 2 | −1.6 |
| 00004_karnataka | *Tadarida* | 2 | +0.1 |
| 00007_karnataka | *Taphozous* | 10 | +0.1 |
| 00008_karnataka | *Tadarida* | 3 | +0.2 |
| 00009_karnataka | *Taphozous* | 1 | −0.1 |
| 00012_karnataka | *Tadarida* | 9 | +0.1 |
| 00014_karnataka | *Taphozous* | 11 | −0.2 |
| 00019_karnataka | *Taphozous* + Chiroptera | 7 | +0.1 |

Pass needed ≥ 3 dB in ≥ 6 of 8. **0 of 8 → FAIL → AVOID** (per the decision table, regardless of P1 / P2 / P3).

**P1 and P2 were not run.** The decision table makes AVOID final once P0 fails, so they could not change the outcome.

### What the spectrograms show (`results/bat_pilots/figs/p0_bat_spectrograms.png`)
- **Faint, very short vertical ticks are visible inside several boxes** (clearest in 00004, 00008, 00014), between about 12 and 16 kHz. These are probably the low-frequency edge of bat pulses, so there is *something* in the copies.
- **But they are tiny next to the background.** In every recording, the 11–16 kHz band is filled with constant noise lines (insects / electrical, e.g. strong lines near 12 and 14.5 kHz) and a loud 5 kHz band.

**A second check, added after P0 failed (it does not change the verdict),** asked whether the median hid sparse pulses (`p0_posthoc_diagnostic.json`):
- Comparing the 95th percentile instead of the median: inside − outside was only −0.4 to +1.0 dB.
- Frames more than 6 dB above the recording's median: 0–3.6% inside boxes vs 0–1.9% outside.
- So the result is not an artefact of using the median. **In the 32 kHz copies the pulses barely rise above the noise in this band.** P1's detector (median + 6 dB) would have fired on almost none of them.

### Decision: **AVOID**
- **Bats stay out of the project's methods and results.** In the viva / report they appear as a limitation, using the AVOID answer drafted above, plus these points:
  - the 32 kHz copies keep only faint traces of the pulses' low-frequency edge, buried in steady 11–16 kHz noise (figure);
  - the bat information is in the 384 / 312.5 kHz originals;
  - with the originals and a separate bat split, the next step would be a zero-shot BatDetect2 test (doc 21 F1 / F3).
- **Still worth doing (cheap, no extra work for us):** send the team the doc 21 §7 questions, so the option exists for future work.
- **Not worth doing before the viva:** P1–P3, any bat model, any bat claims.
