# 35 — Detector v2: plan (written before any v2 run)

Written 2026-11-27, after reading doc 34. The rules below are fixed.

## Honest note on what motivated this

The changes below come from doc 34's diagnostics, and some of those were on **test**: short calls missed, high-pitched calls missed, recall varying by recording. So v2 is not blind to test. To limit that:
- every choice below is fixed now and is not tuned on test;
- the model, threshold and gate are picked on **val** only;
- test is scored once per model.

## What changes from v1

1. **Finer time resolution**: STFT n_fft 512, hop 160 (5 ms), image 1024 × 512 (time × frequency), trained at image size 1024. v1 was 640 × 320, which gave calls ≤ 0.1 s only a few pixels.
2. **Per-recording-style noise removal**: in each image, subtract each frequency row's median (in dB) and keep only what is above it (floor 0). This removes steady background noise (insects, wind, hum), which differs by site. The image is then scaled by its 99.5th percentile.
3. **More training data** (v2b only): all train recordings, not half.

## Two models (same recipe; YOLO11s, ≤ 50 epochs, patience 10, batch 16)

- **v2a** = v2 images, trained on the **same half** of train as v1 (`det_train`). Comparing v2a with v1 isolates the effect of the image changes. It also gives honest boxes on the fusion-fitting half (`train_fit`) for step 3, because it never saw those recordings.
- **v2b** = v2 images, trained on **all** train windows with ≥ 1 bird box (`det_train` + `train_fit`). Step 3 uses it for val, test and test_region, and uses v2a for `train_fit`.

## Measures (as doc 33) plus a recording-balanced recall

- val is dominated by one set of recordings (Uttarakhand: 847 of 2,451 bird boxes, recall 0.93 in v1).
- So the main measure is now **recording-mean recall @ IoU 0.3**: recall per recording, then averaged over recordings that have ≥ 1 bird box. Pooled box recall is still reported.
- Confidence threshold: picked on val to maximise F1 of (recording-mean recall, pooled precision) at IoU 0.3.

## Gate (val, per model)

- **PROCEED to step 3** with v2b (+ v2a on `train_fit`) if v2b's val recording-mean recall ≥ 0.50.
- **WEAK** (0.30–0.50): proceed, expecting a reduced gain.
- **STOP** (< 0.30).
- If v2b fails but v1 or v2a passes, use the best one by val recording-mean recall.

Reported alongside on test and test_region:
- recording-mean recall and pooled recall;
- recall by call duration;
- recall by centre frequency;
- v1 recomputed on the same recording-mean measure.

## Files

- `src/b49_det_dataset.py`: v2 options `--nfft 512 --hop 160 --iw 1024 --ih 512 --denoise`.
- `data/detector_v2/` holds the images and labels.
- `src/b50`/`b51` support these options.
- Outputs go to `results/detector_v2/`.
