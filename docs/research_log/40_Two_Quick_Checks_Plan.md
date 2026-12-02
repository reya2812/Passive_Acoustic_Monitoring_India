# 40 — Two quick checks: time-only human boxes, and a detector-free grid (plan, written before any result)

Written 2026-11-27, after doc 38. Doc 38 showed the call-box design works with human boxes (+0.047) but not with today's detector (−0.005). These two checks decide where the detector work should go. The rules are fixed now.

Everything else is identical to docs 31/36 (`b46` V5 views, `b47` fit):
- per species `s = a·P + c·H + d·Bmax + e·Bmean + b`, weights ≥ 0, shrunk to taxon weights;
- fit on `train_fit`, λ picked on val;
- compared with the NONE refit control;
- bootstrap over recordings (500, seed 1404).

## Check A — do the calls need their pitch range, or only their timing?

- **Input:** the same human call boxes as doc 32, but with **no band-pass**. Each call is still centred in its own 5 s, with the rest turned down 20 dB; only the frequency limits are removed. This is what a time-only detector could supply.
  - Frog boxes without frequency bounds were already unfiltered in doc 32, so they are unchanged.
- **Rule** (test cmAP minus NONE):
  - **TIME IS ENOUGH**: ≥ +0.02 with CI lower bound > 0, and Jharkhand ≥ −0.01. Then the next detector should find call times only. The current detector already gets timing right about twice as often (test time recall 0.53 vs 0.27).
  - **PARTLY**: CI lower bound > 0, but below +0.02 or Jharkhand fails. Frequency carries part of the gain.
  - **FREQUENCY NEEDED**: no gain with CI lower bound > 0.
- Also reported: share of doc 32's +0.047 kept.

## Check B — skip the detector: a fixed grid of tiles

- **Input:** every window is cut into fixed tiles, with no detector:
  - **9 time slots**: 1 s long, starting every 0.5 s (0, 0.5, …, 4.0 s);
  - **3 frequency bands**: 0–3 kHz, 3–7 kHz, 7–16 kHz;
  - so 27 tiles per window, the same on train, val and test.
- Each tile is turned into a V5 view: 5 s centred on the tile, the rest turned down 20 dB, band-passed to the tile's band. Then Bmax and Bmean are taken over the 27 tiles. The learned weights decide how much to trust them.
- This is honest on every split, because no part of it was trained on our boxes.
- **Rule** (doc 36 sizes, test cmAP minus NONE):
  - **ADOPT**: ≥ +0.02 with CI lower bound > 0, and Jharkhand ≥ −0.01. The grid replaces the detector.
  - **PARTIAL**: CI lower bound > 0, but below the bar.
  - **NOT YET**: otherwise.
- Also reported (not part of the decision): the grid plus BirdNET, compared with doc 38's detector + BirdNET system (test 0.607).

## Not changed

Splits, the Perch ONNX, the audio, val/test (not augmented), and the NONE control are all unchanged. Nothing is pushed to the team repo.

## Files

- `src/b57_grid_boxes.py` builds the grid.
- `src/hpc_quick_checks.sh` runs both checks.
- Results go to `results/quick_checks/{time_oracle,grid}/`.
