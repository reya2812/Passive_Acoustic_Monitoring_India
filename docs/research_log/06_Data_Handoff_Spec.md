# Data hand-off spec: what I need to run Baselines 1 & 2

For: teammates doing preprocessing. From: baselines (Perch 2.0, frozen). Nov 12, 2026.

**TL;DR.** Send **whole recordings** (not pre-cut windows) as **32 kHz mono 16-bit FLAC**, plus **four small CSV tables** (recordings, boxes, splits, noise bank). I'll cut the 5 s windows, map labels and build the mixtures myself, so we don't ship 50 GB of float32 windows. Type A alone is enough for tomorrow.

---

## 1. Audio

| Item | Want | Why |
|---|---|---|
| Unit | **One file per recording** | Baseline 2 needs calls at arbitrary offsets and windows at any hop; also avoids ~70k tiny files |
| Format | **FLAC, 16-bit PCM** (WAV 16-bit also fine) | ~6–9 GB for Type A vs ~25 GB as float32; no loss that matters for Perch |
| Sample rate | **32,000 Hz** | Perch 2.0 input |
| Channels | **Mono** (average channels) | Perch input; 2 Punjab files are stereo |
| File name | `{media_file_name}.flac`, using the **metadata.csv name** | ⚠️ The running number in the zip file names differs from metadata.csv (zip `00003_andhraPradesh_20240303_0d60986f` is metadata `00001_andhraPradesh_20240303_0d60986f`). Match files to metadata on the part **after** the first `_` (`state_date_hash`), never on the full name, or labels attach to the wrong recording |
| Loudness | **No normalisation, no gain change** | SNR is an evaluation stratum; Perch has its own frontend |
| Filtering | **No denoising, no band-pass, no trimming silence** | We are measuring how Perch handles noise |
| Resampler | Polyphase or soxr, anti-aliased; name it in the README | Reproducibility |

If you've already made pre-cut windows and can't change it: send them **sharded** (one `.npz` per recording, `int16` or `float16`, shape `[n_windows, 160000]`) together with `windows.csv`. Not one file per window, not float32.

## 2. Tables (CSV or Parquet)

All times in **seconds from the start of the original recording**. All frequencies in **Hz**.

### `recordings.csv` (one row per recording)
`recording_id` (= media_file_name) · `audio_path` · `source` (`ien_a` / `ien_b` / `ien_bg`) · `state` · `contributor_group` (whatever the split uses) · `recording_date` · `lat` · `lon` · `orig_sr_hz` (**from the file header**, not the rounded metadata) · `duration_s` · `split` · flags: `sr_below_32k`, `ultrasonic`, `duplicate_audio`, `time_mismatch`

### `boxes.csv` (one row per annotation box, strong labels)
`box_id` · `recording_id` · `t0` · `t1` · `f_low` · `f_high` · `freq_annotated` (False for the 1–44,000 Hz placeholder boxes) · `class_key` (GBIF `usageKey`) · `species_key` · `scientific_name` · `canonical_name` · `rank` · `taxon_class` / `order` / `family` / `genus` · `is_species` · `validation` · `nested_in_same_class`

Cleaning I expect (or send the raw table and I'll do it):
- drop boxes with `validation == 0`; keep `1` and `NA`
- drop boxes with missing times/frequencies, `t1 <= t0` or `f_low >= f_high`
- drop **all** boxes of a recording whose boxes start > 5 s past the end of the audio (timings misaligned; 6 Type A recordings, e.g. a 600 s Arunachal file with boxes at 1,900 s)
- boxes with exactly `f_low = 1, f_high = 44000` are **time-only** labels (10,223 boxes, all frogs): keep them, set `freq_annotated = False`
- clip `f_high` to 16,000 Hz and to the file's Nyquist; drop boxes lying entirely above 16 kHz
- `nested_in_same_class` = box lies fully inside a larger box of the same species in the same recording (~15% of boxes)

### `splits.csv` (fixed, never regenerated)
`recording_id` · `split` (`train` / `val` / `test`) · `contributor_group` · seed and rule in the README. Requirements: grouped by contributor (× state); no recording in two splits; the duplicate-audio pair in the same split; every main taxon present in val and test.

### `noise_bank.csv` (needed for Baseline 2)
`recording_id` · `t0` · `t1` · `noise_type` (wind / traffic / voices / rain / insect_chorus / other) · `rms_dbfs` · `split` · `checked_by_ear` (bool). **Train split only** goes into mixtures.

### Weak labels, Type B (can wait until after the review)
`recording_id` · `class_key` · `scientific_name` (one row per species present in the file).

## 3. What I'll do on my side (so you don't have to)
- Cut 5 s windows (non-overlapping for evaluation), zero-pad the last one, and map boxes to windows with overlap seconds and fraction (documented threshold).
- Run Perch 2.0 once per window. Implementation: **ONNX export of the official Kaggle Perch v2** (`models/perch_v2_onnx/perch_v2.onnx`, SHA-256 in `perch_v2.onnx.sha256`; README claims ≤ 1e-5 difference from the official TFLite). Cache the embedding (1536, float16) and logits (14,795, float16) keyed by `window_id`. If anyone else extracts features, **use the same file** or tell me.
- Baseline 1a: Perch logits vs IEN labels (needs an IEN ↔ Perch name map, e.g. *Cuculus varius* = *Hierococcyx varius*). Baseline 1b: logistic regression on embeddings.
- Baseline 2: 2-source (then 3-source) mixtures from train-split calls + train-split noise, full metadata and seed per mixture; same head, same splits, real test set only.

## 4. Please don't
- Normalise, denoise, filter or trim audio.
- Drop empty windows or recordings without boxes (evaluation needs every window).
- Use val/test recordings for anything synthetic.
- Rename files away from the metadata names, or re-shuffle the split after sharing it.

## 5. Minimum to start tomorrow
1. Type A audio (32 kHz mono FLAC, whole recordings)
2. `recordings.csv` + `boxes.csv` + `splits.csv`
3. `noise_bank.csv` (train split) for Baseline 2

Plus a short README: code commit, resampler, seed, any rows dropped and why.

## 6. Delivery
- **Where:** one shared folder (Drive / OneDrive / HPC path); tell me the link. Keep the layout `audio/`, `tables/`, `README.md`.
- **When:** Type A + tables as early as possible on **Nov 12–13**; Perch extraction takes ~1–1.5 h on my laptop before any results exist. If the audio isn't ready yet, send the tables first so I can build the window labels and the IEN ↔ Perch name map in parallel.
- **Checksums:** include a `SHA256SUMS` file so I can verify the copy.
- Questions → me, before changing any of the "please don't" items.
