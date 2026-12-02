# 42 — Time-only call detector (plan, written before any result)

Written 2026-11-27, after doc 41.
- Doc 41 showed that human call **timing alone** gives the best system so far: test 0.651, +0.063 vs NONE, Jharkhand +0.043. So the detector only needs to say *when* a call happens.
- Per-call view from now on = **V5 without band-pass**: 5 s centred on the call, the rest turned down 20 dB, full frequency range. In code this is a box with f_low 0 and f_high 16,000, which b46 leaves unfiltered.

Everything downstream is unchanged from docs 36/40:
- b46 V5 scores;
- b47 learned per-species weights on `train_fit`, λ picked on val;
- compared with the NONE refit control;
- bootstrap over recordings.

## Stage 1 — today's YOLO detector, used for timing only

Take doc 38's boxes:
- v2a boxes on `train_fit`, v2b boxes on val / test / test_region;
- same thresholds, top 10 per window.

Then drop each box's frequency limits. Nothing is retrained.

## Stage 2 — a dedicated time-only detector (1-D sound-event detector)

- **Input**: 64-band log-mel spectrogram of each 5 s window (n_fft 1024, 10 ms hop → 501 frames, 50 Hz–16 kHz). From every band, subtract its median over time (removes steady site noise, as in detector v2).
- **Labels**: for each 10 ms frame, 1 if any **call-level box of any taxon** covers it. These are the same call boxes as the human-box test (birds, frogs, mammals, all class-agnostic). The detector says *where*, not *what*.
- **Model**: a small CRNN:
  - 4 conv blocks (32-64-128-128 channels, pooling over frequency only);
  - a bidirectional GRU (128);
  - one output per frame;
  - frame-wise BCE loss.
  - Training augmentation only: random time shift, frequency and time masking.
- **Training windows**: all windows of the training recordings, with empty windows sub-sampled to at most the number of windows that have calls.
- **Two models, as in doc 35**:
  - **Ta**: the detector half of train (`det_train` recordings). Gives honest intervals on `train_fit`.
  - **Tb**: all train recordings. Used for val / test / test_region.
- **Training settings**: AdamW (learning rate 1e-3), batch 64, at most 40 epochs, keep the epoch with the best val frame-level AP, patience 8.
- **From frame scores to calls**:
  1. median filter over 5 frames;
  2. keep frames ≥ θ;
  3. merge gaps < 0.1 s;
  4. drop intervals < 0.03 s;
  5. score each interval by its peak;
  6. keep the top 10 per window.
- **θ** is picked on val: the best F1 of (recording-mean time recall, pooled interval precision) at time-IoU 0.3, against all-taxa call boxes.

### Detector gate (val, Tb)

Measure: recording-mean time recall at IoU 0.3 against all-taxa call boxes.
- ≥ 0.50: **PROCEED**
- 0.30–0.50: **WEAK** (proceed)
- < 0.30: **STOP**

Also reported:
- bird-only time recall, pooled (for comparison with YOLO v2b: test 0.53);
- recall by call duration;
- intervals per window in windows with no calls;
- test and test_region.

## Decision rule for both stages (doc 36 sizes, test cmAP minus NONE)

- **ADOPT**: ≥ +0.02 with CI lower bound > 0, and Jharkhand ≥ −0.01.
- **PARTIAL**: CI lower bound > 0, below the bar (or Jharkhand fails).
- **NOT YET**: no gain with CI lower bound > 0.

If both stages ADOPT, the one with the higher **val** cmAP becomes the system. Also reported: share of the timing-only human-box gain kept (÷ +0.063).

BirdNET is **left out** of these runs: the branch + BirdNET interaction in docs 38/41 is unexplained, so it is checked separately before being combined again.

## Unchanged

Splits, the Perch ONNX and the audio are unchanged. val and test are not augmented. Nothing is pushed to the team repo. Heavy work runs on the HPC.

## Files

- `src/b58_sed_features.py`: features and frame labels.
- `src/b59_sed_train.py`: training and frame scores.
- `src/b60_sed_intervals.py`: θ pick, gate and intervals in the `pred_boxes.csv` format, so `b53` / `hpc_step3.sh` run unchanged.
- Results go to `results/time_detector/`.
