# 33 — Step 2: a bird call detector (finds WHERE calls are, not WHICH species)

Written 2026-11-27, **before any detector was trained**. The rules are fixed. Follows doc 32 (perfect-box test: GO, from birds and mammals).

## Goal

Train a detector that draws boxes around individual calls on a 5 s spectrogram. Its boxes replace the human ones in step 3, which reruns doc 31/32's evaluation unchanged.

## Data

- **Images**: one per 5 s grid window. Linear-frequency spectrogram (STFT n_fft 1024, hop 256, Hann, 32 kHz), log power, clipped per image to [p1, p99.5] dB, then uint8. Time on x, 0–16 kHz on y with low frequency at the bottom.
- **Labels**: call-level bird boxes from `window_boxes.csv` ∩ `boxes_call_level.csv` (outer bouts removed), clipped to the window. Window-relative time and Hz map directly to pixels.
  - Boxes shorter than 0.02 s, or with < 30% of the box inside the window, are dropped from training labels (kept for evaluation).
  - One class: "call".
- **Train on half of train**: the half of train recordings that is **not** in the fusion-fitting subset (`b41.window_subset`, seed 1404). This keeps step 3 honest, because the detector never saw the recordings whose boxes the fusion weights are fitted on.
  - Windows used: those with ≥ 1 bird box.
  - Empty windows are not used: labels cover target species only, so "empty" windows may hold unlabelled calls.
- **Val** (model selection, threshold) = val windows with ≥ 1 bird box. **Test / test_region** = evaluation only.

## Model

- Ultralytics YOLO (detect, small model "s", COCO-pretrained), image size 640, ≤ 100 epochs, early stop on val mAP50.
- Default augmentation, except **no vertical flip** (frequency is meaningful) and no mosaic in the last 10 epochs.
- Run on the Plaksha HPC GPU.

## Measures (bird boxes; mammals reported zero-shot)

- **Box recall**: share of human boxes matched by a predicted box with IoU ≥ 0.3 (also reported at 0.5). Also time-only IoU ≥ 0.3, since time matters most for the V5 crop.
- **Precision**: share of predicted boxes that match a human box. This **underestimates** true precision, because unlabelled calls count as false.
- Confidence threshold: picked on val to maximise F1 at IoU ≥ 0.3, then fixed for test.
- Also: predicted boxes per window in empty windows (false-box rate where nothing is labelled).

## Gate (pre-registered)

- **PROCEED to step 3** if val box recall at IoU ≥ 0.3 is ≥ 0.50 at the chosen threshold.
- **WEAK**: 0.30–0.50. Proceed to step 3 anyway, but expect most of doc 32's gain to be lost.
- **STOP**: < 0.30. Fix the detector first (more epochs, mel scale, larger model) before step 3.

The real test is step 3 (system ranking with detector boxes vs the NONE control, same rule as doc 31). This gate only stops a clearly broken detector from wasting a step-3 run.

## Files

- `src/b49_det_dataset.py` builds the images and labels.
- `src/b50_det_train.py` trains the detector.
- `src/b51_det_eval.py` evaluates it.
- Outputs go to `results/detector/` on the HPC, copied back.

## Amendment (2026-11-27, before any detector finished training)

The HPC GPU queue is long, so two runs go in parallel. Same data, labels, measures and gate.

- **HPC run (primary)**: as planned. YOLO11s, image size 640, ≤ 50 epochs, patience 10.
  - Cap lowered from 100 epochs before training started.
  - The first HPC attempt crashed after 2 minutes on a broken validation folder (relative symlinks), before any epoch. Fixed and re-queued.
- **Mac run (backup)**: YOLO11n, image size 320, 15 epochs, patience 5, AMD GPU (MPS, with CPU fallback for NMS).
  - It is smaller because the Mac trains at about 0.22 s per image.
  - If it is the only one that finishes, its gate result is reported as **a lower bound** for the planned detector: a smaller model on half-size images.
- If both finish, the HPC run decides the gate and the Mac run is reported alongside.
