# PAM India — preprocessing pipeline

Turns the India Ecoacoustics Network (IEN) dataset into leakage-free, Perch-ready 5 s windows with
box labels mapped onto Perch's time–frequency grid at three scales, per-box SNR, and per-window
overlap type. Uses IEN only (Type A, Type B, background). No BirdCLEF or Xeno-canto.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate        # run this again in every new terminal window
pip install -r requirements.txt
```
Use `python run.py ...` inside the venv (on a Mac plain `python` does not exist outside it).

Download IEN Type A from Zenodo (record 18743214, 27.5 GB) and unzip so that:

```
data/raw/ien_a/metadata.csv, annotations.csv, <audio files, no sub-folders>
data/raw/ien_b/metadata.csv, annotations.csv, <audio>      # Type B, record 18927866 (not used yet)
data/raw/ien_bg/metadata.csv, <audio>                      # background, record 18928201 (not used yet)
models/perch_v2.onnx      # only needed for verify-grid / extract / mine-noise; the baselines use the official Kaggle Perch v2 ONNX
```

Easiest download: `pip install zenodo_get`, then `cd data/raw/ien_a && zenodo_get 18743214`.

**Facts about the real Type A download (all handled by the code, but they surprised us):**
- The CSVs are named `type_A_metadata.csv` and `type_A_annotations.csv`: copy them to `metadata.csv` / `annotations.csv`.
- The audio files **have no `.wav` extension** (they are valid WAV), and the unzipped files have **different sequence numbers**
  from the CSVs (zip `00011_arunachalPradesh_20241118_4f9bdbaf` is `00001_...` in the CSV). Files are matched on the part after the
  first `_` (state_date_hash). Do not rename anything.
- `taxa_info` and `media_info` are Python-style dicts (single quotes), not JSON.
- Frequencies are in Hz, times in seconds. Files are 10 min long, many are 48 kHz, 417 are stereo.

## Run, in order

| Stage | Command | Output (data/processed/) |
|---|---|---|
| 0 | `python run.py inspect` | Prints real columns. **Fix `config.yaml` until nothing is flagged.** |
| 1 | `python run.py index` | `files`, `boxes_a`, `labels_b`, `species_vocab`, `cleaning_report` |
| 2 | `python run.py splits` | `split` column in `files` (contributor-grouped) |
| 3 | `python run.py cache` | 32 kHz mono **16-bit** FLAC copies in `data/audio_flac16/` (one file per recording; resumable) |
| 4 | `python run.py windows` | `windows`, `window_boxes` (grid cells, SNR, overlap type). Optional for the baselines (they cut their own windows) |
| 5 | `python run.py noise-bank` | `noise_bank` |
| 6 | `python run.py verify-grid` | Confirms Perch's mel formula and frame hop with test tones |
| 7 | `python run.py extract` | `perch_features.h5` (embedding, logits, spatial map) |
| 8 | `python run.py mine-noise --labels models/labels.csv` | rain / insect candidates to listen to |
| 9 | `python run.py synth` | `synthetic/*.flac`, `synthetic_windows`, `synthetic_boxes` |
| 10 | `python run.py pairs` | `pairs/*.flac`, `pair_windows`, `pair_boxes`: two real training windows summed, union labels |
| 11 | `python run.py rank-annotation --labels models/labels.csv` | `annotation_candidates`: ~1 h of held-out windows to label fully (overlap test set) |
| 12a | `python run.py aug-preview -n 20` | `aug_preview/`: mixed clips (wav + spectrogram with boxes) for listening checks |
| 12b | `python run.py aug-stats` | species per clip with vs without mixing |
| 13 | `python run.py qc` | leakage checks, strata (overlap, SNR, polyphony, cross-taxon), spectrogram plots |
| 14 | `python run.py export` | `data/export/`: `recordings.csv`, `boxes.csv`, `splits.csv`, README, `SHA256SUMS` (hand-off for the baselines) |

After `index`, look at the boxes-per-state table and set `splits.holdout_states` for the region-transfer test, then run `splits`.
We use `[jharkhand]`: 3 contributors who recorded nowhere else, so holding it out costs no training data. Holding out
Uttarakhand or Himachal would remove contributors who also recorded in Karnataka etc. (>7,000 boxes).

Minimal path for the hand-off (stages 0-3, 7-8 are not needed): `inspect`, `index`, `splits`, `cache`, `export`. Chain them with `&&`
so a failed `splits` check stops the rest: `python run.py splits && python run.py cache && python run.py export`.

After `windows`, use the printed box-SNR quantiles to set `synthetic.snr_db`.

Test the whole pipeline without real data: `python tests/make_test_ien.py data/raw`, then run the
stages with `extract --mock`.

## Decisions that differ from the earlier plan

- **Normalisation.** Stored audio is never normalised. At model input each window gets Perch's own
  normalisation (remove mean, peak to 0.25, as perch-hoplite does). This is a gain on the whole window,
  so it does not change SNR. The earlier plan said to skip it, which would feed Perch out-of-distribution
  levels.
- **Split unit = contributor**, not contributor × state. The same person uses the same recorder and
  annotation habits across states. A contributor who recorded in a held-out state is moved wholly to
  `test_region`.
- **Mel-correct grid.** The 4 frequency cells of the 16 × 4 map span 60–945, 945–2,863, 2,863–7,013 and
  7,013–16,000 Hz (HTK mel). Most bird and insect calls fall into just two cells, so frequency-separated
  overlaps are not resolvable at that scale. The pipeline also stores 32 × 8 and 63 × 16 cells for
  intermediate backbone stages.
- **Label completeness is recorded**, not assumed: `label_completeness` is `target_species_only` for
  Type A, `file_level_bag` for Type B and `noise_only` for background. Training must treat unboxed
  regions of Type A as *unlabelled*, not negative.
- **Synthetic crops are band-pass filtered** to their box band (±10%) before mixing, which removes the
  crop's own out-of-band background.
- **Rain / insect-chorus noise** is mined from IEN itself (Perch logits on unboxed windows, then listened
  to), not from BirdCLEF.

## Added after the first run on real IEN Type A (Nov 12)

- **File matching** on `state_date_hash` (see Setup). Two metadata rows (J&K, `..._6d6d523e`) point to byte-identical audio: they share one
  file and are flagged `duplicate_audio`.
- **Box cleaning** (`cleaning_report.csv` lists the counts): failed validation, missing/invalid times or frequencies, boxes entirely above
  16 kHz or the file's own Nyquist, and **all boxes of a recording whose boxes start >5 s past the end of the audio** (6 recordings,
  timings misaligned; flagged `time_mismatch`). 36,737 annotation rows -> 36,381 kept.
- **Time-only boxes.** 10,223 boxes (all frogs, one team) carry the placeholder band 1-44,000 Hz. They are kept with `freq_annotated = False`:
  use them for time and class, never for a frequency band (do not band-pass a synthetic crop with them).
- **Cache is 16-bit FLAC** (`audio_flac16/`), mono, `scipy.signal.resample_poly`; overshoot is clipped at +-1, never rescaled.
- **Splits, by contributor, with three additions** (`splits` in `config.yaml`):
  1. `holdout_states: [jharkhand]` forms `test_region`; report it separately from `test`.
  2. Two teams hold ~97% of all frog boxes and share no frog species. They are split by **recording night**
     (`date_grouped_contributors`); otherwise a whole team (and every frog species it recorded) lands in one split.
     Same recorders and sites can then appear in train and val/test for frogs only. Report frog results with that caveat.
  3. Groups are assigned by a seeded local search (`species_weight`, `search_restarts`, `search_iters`; deterministic for a given seed) that
     balances every taxon across splits and keeps few val/test species unseen in train. `require_taxa` / `require_min_boxes`: the stage
     fails if any main taxon has fewer than 50 boxes in val or test.
  There are only 35 contributors, so scores depend on which people land in test: repeat key results on a second split seed.
- **Unboxed audio is unlabelled, not empty.** A window with no boxes (`overlap_type = empty`) can contain real calls.

## Real Type A numbers (for sanity checks)

1,703 recordings from 22 states/UTs, 35 contributors, 362 species-rank classes. Boxes: Aves 18,881, Amphibia 16,243, Mammalia 786,
Insecta 445, other 26. Sample rates: 92 files below 32 kHz (cannot reach 16 kHz), 31 above 96 kHz (ultrasonic). Real box SNR: median 19 dB,
5th-95th percentile 1-37 dB (draw synthetic SNRs from that range, not from the config default). Actual split counts are written to
`data/export/README.md` by `export`.

## Hand-off package (`python run.py export`)

Writes `data/export/` for the baselines: `recordings.csv`, `boxes.csv`, `splits.csv` (columns follow the data hand-off spec), a README with
the cleaning counts and split rules, and `SHA256SUMS` (tables and audio). Share `data/audio_flac16/` as `audio/` next to it
(layout `audio/<source>/<recording_id>.flac`). Not included yet: `noise_bank.csv` (needs the IEN background subset) and Type B weak labels.
Features must come from the official Kaggle Perch v2 ONNX export, not another copy.

## Overlap / set-prediction additions

- Every window now carries `polyphony` (most distinct species calling at one instant), `n_classes`,
  `taxa` (e.g. `Amphibia|Aves`) and `cross_taxon` (two taxa overlapping in time). On real IEN these are
  lower bounds, because Type A labels only the contributor's target species.
- `window_boxes` carries `taxon_class`, `genus_key`, `family_key` so the decoder is supervised at every rank.
- `synth` mixes 1-5 distinct species, forces cross-taxon mixes in half of multi-call mixtures, and
  low-passes 30% of calls to mimic distant callers (`synthetic.cross_taxon_prob`, `distance_prob`).
- `pairs` sums two real training windows from different contributors: real acoustics, union labels,
  flagged `union_target_species_only` (train with the PU loss, never evaluate).
- `rank-annotation` picks held-out windows where Perch scores many species, or many more than were
  boxed; label every call in them. Tune its logit threshold on a few windows first.

## Training-time augmentation (`pam/augment.py`)

On-the-fly mixing with label union. Use in a training loop:

```python
from pam.common import load_config
from pam.augment import IENWindows, MixConfig, make_loader
cfg = load_config()
train = IENWindows(cfg, "train", MixConfig(p_mix=0.5))   # Baseline B; use mix=None for Baseline A
val = IENWindows(cfg, "val")                              # never mixed (raises if you try)
loader = make_loader(train, batch_size=64)
for epoch in range(n_epochs):
    train.set_epoch(epoch)                                # new, reproducible mixtures each epoch
    for batch in loader:                                  # batch["audio"] (B, 160000) raw 32 kHz
        feats = model(batch["audio"])                     # model wrapper normalises / resamples
        loss = bce(head(feats), batch["target"])
```

Same seed -> identical mixtures, also across different numbers of DataLoader workers.

## Tables

`window_boxes`: `window_id, box_id, t0, t1` (s, relative to window), `f0, f1` (Hz), `species_key`,
`is_species`, `frac_in_window`, `snr_db`, then `{s32,s16,s8}_{t0,t1,f0,f1}` inclusive cell ranges.

`windows`: `window_id, file, source, split, start_s, n_boxes, rms_dbfs, padded, overlap_type`
(`empty / none / same_class_only / time_only / time_freq`), `min_snr_db, snr_bin, noise_type, use,
label_completeness`.
