# PAM India — preprocessing pipeline

Turns the India Ecoacoustics Network (IEN) dataset into leakage-free, Perch-ready 5 s windows with
box labels mapped onto Perch's time–frequency grid at three scales, per-box SNR, and per-window
overlap type. Uses IEN only (Type A, Type B, background). No BirdCLEF or Xeno-canto.

## Setup

```bash
pip install -r requirements.txt
```

Download from Zenodo (in a browser) and unzip so that:

```
data/raw/ien_a/metadata.csv, annotations.csv, <state folders with audio>
data/raw/ien_b/metadata.csv, annotations.csv, <audio>
data/raw/ien_bg/metadata.csv, <audio>
models/perch_v2.onnx      # huggingface.co/justinchuby/Perch-onnx (Apache-2.0), ~410 MB
```

## Run, in order

| Stage | Command | Output (data/processed/) |
|---|---|---|
| 0 | `python run.py inspect` | Prints real columns. **Fix `config.yaml` until nothing is flagged.** |
| 1 | `python run.py index` | `files`, `boxes_a`, `labels_b`, `species_vocab`, `cleaning_report` |
| 2 | `python run.py splits` | `split` column in `files` (contributor-grouped) |
| 3 | `python run.py cache` | 32 kHz mono FLAC copies in `data/cache/` |
| 4 | `python run.py windows` | `windows`, `window_boxes` (grid cells, SNR, overlap type) |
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

After `index`, look at the boxes-per-state table and set `splits.holdout_states` (e.g. one or two
non-Western-Ghats states) for the region-transfer test, then run `splits`.

After `windows`, use the printed box-SNR quantiles to set `synthetic.snr_db`.

Test the whole pipeline without real data: `python tests/make_fake_ien.py data/raw`, then run the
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
