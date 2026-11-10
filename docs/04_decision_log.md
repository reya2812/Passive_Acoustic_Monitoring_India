# PAM India — decision log

Newest first. One line per decision, with the reason.

## 2026-11-08
- The TA's augmentation (additive mixing with label union) is **not novel**: BirdCLEF 2024 2nd and 3rd place and Perch 2.0 already use it. Treat it as a standard baseline technique. Possible small contribution: box-aware label pooling (keep a partner's species only if its call lands in the pasted segment), compared against BirdCLEF-style whole-clip labels as an ablation.

## 2026-11-07
- New phase (TA direction): baselines first. Frozen backbone + linear probe, Baseline A (no mixing) vs B (on-the-fly mixing, p = 0.5), 3 seeds, seed 1404. Mixing during training only; no new dataset is saved.
- Models to baseline: Perch 2.0, BirdNET v2.4, BirdMAE (+ attentive probe); BEATs optional. BirdCODE only as an off-the-shelf bird comparison.
- Roles: Rohan + friend on augmentation; friend on the Perch wrapper; others on data pipeline, evaluation script, other model wrappers.
- Second novelty added: cross-taxon set prediction for overlapping calls (slots grouped by taxon), results reported by number of callers and overlap type.
- Main novelty: learning from crowd-sourced, incomplete labels (contributor-aware positive-unlabelled loss, genus/family partial labels, open-set output).
- Datasets: IEN Type A, Type B and background only; BirdCLEF 2024 and Xeno-canto dropped. 2–4 h of our own fully labelled audio is the only precision test set.
- Splits by contributor (not contributor × state). Perch's own per-window normalisation at model input. Unboxed Type A audio = unlabelled, not negative.
- IEN is CC-BY-NC: publishable, not sellable without permission.

## Open questions
- IEN Zenodo schema not yet verified (run `python run.py inspect` after download).
- Contents of the IEN background subset (does it include rain / insect chorus?).
- Did IEN contributors use BirdNET to find calls?
