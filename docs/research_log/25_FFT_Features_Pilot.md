# FFT / audio-signature features for audible taxa (meeting point 6)

*Plan and pass marks written 18 November 2026, **before** any run. Results are added below and the rule is not edited.*

## Why

- **Meeting point 6 asked for FFT / audio-signature inputs.** Docs 21–22 answered it for bats (AVOID: the 32 kHz copies hold no usable bat signal).
- **It was never tested for birds, frogs or insects.**
- **Why it could help:**
  - Perch's input is a 128-bin *mel* spectrogram (60 Hz–16 kHz). Mel bins get wide at high frequency, so fine detail in the 8–16 kHz band (insects, some frogs, high-pitched birds) is compressed.
  - A plain linear-frequency FFT summary keeps that detail.

## Method (`src/b39_fft_features.py`, `src/b40_fft_head.py`)

**Features, per 5 s window.** Same windows and the same cached 32 kHz audio (team loader `load_mono_32k` + `cut_window`) as the Perch features:
1. STFT: n_fft 1024, hop 512, Hann window.
2. 64 linear bands of 250 Hz each, 0–16 kHz; log band energy per frame.
3. **Gain-invariant:** each frame's log energies have the window's mean log energy (over all bands and frames) subtracted. Recording level then can't act as a feature.
4. Per band, summarised over frames: mean, standard deviation, 95th percentile → **192 features**.
5. Standardised with train means / SDs.

**Heads** (the same `fit_logreg` solver as head A, balanced per-class weights):

| Head | Input | L2 |
|---|---|---|
| **A** (baseline, unchanged) | Perch embedding (1536) | 0.1 (doc 08, picked on val from {0.1, 0.3, 1, 3}) |
| **A+F** | Perch embedding + FFT features (1728) | picked on val from the same grid {0.1, 0.3, 1, 3} |
| F (reported only) | FFT features (192) | same grid, picked on val |

**Primary metric:** head cmAP over all species with test positives (as in docs 08 and 12). Paired bootstrap over recordings, 500 resamples, seed 1404.

## Decision rule

- **PASS** (FFT features worth putting into the system) if A+F vs A has:
  1. test cmAP up by **≥ +0.01**, with the CI lower bound **> 0**; **and**
  2. test_region cmAP **not down by more than 0.01**.
- **FAIL** otherwise. Point 6 then closes as "FFT inputs tested; no gain on frozen Perch for audible taxa".

**Honest note on PASS:** a pass here is head-only. The PU loss also passed head-only (doc 12) and then failed inside the full system (doc 13). So a PASS would only allow a further pre-registered test inside LF-1 + calibration, after the viva. It would **not** change the current system.

**Reported but not deciding:**
- cmAP by taxon (frogs and insects especially);
- the FFT-only head F (does the FFT summary carry species information on its own?);
- val cmAP for all three heads.

## Results

*(added after the run)*

*Run 18 November 2026: `src/b39_fft_features.py` (48,555 windows, 6 min), then `src/b40_fft_head.py`. Code not changed after the rule above.*

| cmAP | Head A (Perch embedding) | **A+F (embedding + FFT)** | F (FFT only) |
|---|---|---|---|
| L2 picked on val | 0.1 (doc 08) | 0.3 | 0.1 |
| val | **0.456** | 0.438 | 0.056 |
| **test** | **0.387** | 0.382 | 0.073 |
| A+F − A [95% CI] | | **−0.005 [−0.030, +0.013]**, P(>0) 0.21 | |
| test birds / frogs / mammals | 0.399 / 0.491 / 0.232 | 0.395 / 0.486 / 0.210 | 0.060 / 0.267 / 0.016 |
| **test_region** | 0.289 | 0.297 | 0.057 |
| A+F − A [95% CI] | | +0.008 [−0.009, +0.027] | |

**Against the rule:** test +0.01 with CI > 0 needed; got −0.005 ✘. **→ FAIL.**

**Reading:**
- **On their own, the FFT summaries carry little species information** (cmAP 0.07). Frogs are the exception (0.27), but frog calls are already handled well by the head.
- **Added to the Perch embedding, they add nothing.** val drops (−0.018), test is level, test_region is slightly up within noise.
- Perch's mel front end loses no species information that a linear 250 Hz band summary recovers.
- **Point 6 closes:**
  - FFT / audio-signature inputs were tested for audible taxa (no gain) and for bats (no usable signal in the 32 kHz copies, doc 22).
  - The remaining route is full-band ultrasonic audio for bats, which needs new data.

**Files:** `results/fft_pilot/` (`fft_features.npz`, `metrics.json`, `run.log`).
