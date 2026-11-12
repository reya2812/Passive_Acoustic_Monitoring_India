"""PAM India preprocessing. Run the stages in order:

    python run.py inspect        # print real CSV columns; fix config.yaml if anything is flagged
    python run.py index          # clean + join IEN A / B / background -> files, boxes_a, labels_b, species_vocab
    python run.py splits         # contributor-grouped splits (+ optional held-out states)
    python run.py cache          # 32 kHz mono FLAC cache of every file
    python run.py windows        # 5 s windows, boxes per window, Perch grid cells, SNR, overlap type
    python run.py noise-bank     # background windows with level and noise type
    python run.py verify-grid    # (needs models/perch_v2.onnx) confirm mel formula + frame hop
    python run.py extract        # frozen Perch 2.0 pass -> perch_features.h5
    python run.py mine-noise --labels models/labels.csv   # rain / insect candidates from IEN itself
    python run.py synth          # synthetic mixtures from training-split crops + backgrounds
    python run.py pairs          # real-audio overlaps: sums of two real training windows, union labels
    python run.py rank-annotation --labels models/labels.csv   # held-out windows to annotate fully (overlap test)
    python run.py aug-preview -n 20   # 20 mixed clips (wav + spectrogram) to listen to; checks reproducibility
    python run.py aug-stats      # species per clip with and without mixing
    python run.py qc             # leakage checks, strata tables, spectrogram plots
    python run.py export         # hand-off package for the baselines: recordings / boxes / splits tables, README, checksums
"""
import argparse

from pam.common import load_config

if __name__ == "__main__":  # needed: macOS starts worker processes by re-importing this file
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--mock", action="store_true", help="extract with a random stand-in model (testing)")
    ap.add_argument("--spatial", default="boxed", choices=["all", "boxed", "none"])
    ap.add_argument("--labels", default="models/labels.csv")
    ap.add_argument("-n", type=int, default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)

    if a.stage == "inspect":
        from pam.index import inspect; inspect(cfg)
    elif a.stage == "index":
        from pam.index import build_index; build_index(cfg)
    elif a.stage == "splits":
        from pam.splits import make_splits; make_splits(cfg)
    elif a.stage == "cache":
        from pam.windows import cache_audio; cache_audio(cfg, a.workers)
    elif a.stage == "windows":
        from pam.windows import make_windows; make_windows(cfg, a.workers)
    elif a.stage == "noise-bank":
        from pam.synth import noise_bank; noise_bank(cfg)
    elif a.stage == "verify-grid":
        from pam.perch import verify_grid; verify_grid(cfg)
    elif a.stage == "extract":
        from pam.perch import extract; extract(cfg, store_spatial=a.spatial, mock=a.mock)
    elif a.stage == "mine-noise":
        from pam.synth import mine_noise; mine_noise(cfg, a.labels)
    elif a.stage == "synth":
        from pam.synth import synthesize; synthesize(cfg, a.n)
    elif a.stage == "pairs":
        from pam.synth import sum_pairs; sum_pairs(cfg, a.n)
    elif a.stage == "rank-annotation":
        from pam.synth import rank_for_annotation
        import os; rank_for_annotation(cfg, a.labels if os.path.exists(a.labels) else None)
    elif a.stage == "aug-preview":
        from pam.augment import preview; preview(cfg, a.n or 20)
    elif a.stage == "aug-stats":
        from pam.augment import label_stats; label_stats(cfg)
    elif a.stage == "qc":
        from pam.qc import run_qc; run_qc(cfg)
    elif a.stage == "export":
        from pam.export import export; export(cfg)
    else:
        raise SystemExit(__doc__)
