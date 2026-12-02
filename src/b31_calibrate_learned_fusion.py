"""Doc 17 follow-up: run b18 calibration UNCHANGED on the learned fusion LF-1 (b30) instead of doc 10's fusion.

b18 rebuilds Fusion(A) with b16's val-searched weights via `fuse`; here `fuse` is replaced by a function that
returns the saved LF-1 scores, and a stub fusion dir carries LF-1's val cmAP for b18's consistency check.
Everything else in b18 (hierarchical Platt, lam by cross-fitting, global threshold on val, reporting) is as is.

Usage: python b31_calibrate_learned_fusion.py <repo> <features_dir> <name_map.csv> <team_baselines_dir> <learned_fusion_dir> <out_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import b12_team_baselines as b12  # noqa: E402
import b18_calibration as b18  # noqa: E402


def main(repo, feat, map_csv, base, lfdir, out):
    out.mkdir(parents=True, exist_ok=True)
    W, Y, vocab = b12.load_windows(repo)
    z = np.load(lfdir / "scores.npz")
    assert (z["window_id"] == W["window_id"].to_numpy().astype(str)).all()
    LF = z["LF1"].astype(np.float32)
    va = (W["split"] == "val").to_numpy()
    stub = out / "fusion_stub"; stub.mkdir(exist_ok=True)
    (stub / "metrics.json").write_text(json.dumps({
        "picked": {"A": "A_raw_taxon"},
        "val_search": {"A_raw_taxon": {"val_cmAP": b12.cmap(LF[va], Y[va])[0],
                                       "per_taxon": {t: {"w": 0.5} for t in ["Aves", "Amphibia", "Mammalia", "other"]}}},
        "note": "stub: b18's fuse() is replaced by the learned fusion LF-1 from " + str(lfdir)}))
    b18.fuse = lambda P, H, w, has_p, seen, norm, stats: LF.copy()
    b18.main(repo, feat, map_csv, base, stub, out)


if __name__ == "__main__":
    main(*(Path(a) for a in sys.argv[1:7]))
