"""Re-score saved A / B / Perch-logit scores under two per-class threshold rules (no refitting).

  median      : b12 default. Classes with no val positive get the median of the tuned thresholds.
  untuned_off : classes with no val positive never fire (threshold = +inf).

Usage: python b14_threshold_check.py <repo_preprocessing_dir> <results_dir> <name_map.csv>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from b12_team_baselines import load_windows, evaluate  # noqa: E402
from b04_baseline1 import per_class_threshold  # noqa: E402

repo, res, nmap = Path(sys.argv[1]).resolve(), Path(sys.argv[2]), Path(sys.argv[3])
W, Y, vocab = load_windows(repo)
z = np.load(res / "scores.npz")
assert (z["window_id"] == W["window_id"].to_numpy().astype(str)).all()
nm = pd.read_csv(nmap, dtype={"perch_idx": str})
pidx = dict(zip(nm["class_key"], nm["perch_idx"].fillna("")))
vocab_1a = np.array([bool(pidx.get(k, "")) for k in vocab["species_key"]])
sp = {s: (W["split"] == s).to_numpy() for s in ["train", "val", "test", "test_region"]}
taxon = vocab["taxon_class"].to_numpy(); seen = Y[sp["train"]].sum(0) > 0
out = {}
for name in ["Perch_logits", "A", "B"]:
    S = z[name].astype(np.float32)
    cols = np.flatnonzero(vocab_1a) if name == "Perch_logits" else np.arange(len(vocab))
    Sv, Yv = S[sp["val"]][:, cols], Y[sp["val"]][:, cols]
    th_med = per_class_threshold(Sv, Yv)
    tuned = Yv.sum(0) > 0
    th_off = np.where(tuned, th_med, np.inf)
    out[name] = {"classes": int(len(cols)), "tuned_on_val": int(tuned.sum())}
    for rule, th in [("median", th_med), ("untuned_off", th_off)]:
        for s in ["test", "test_region"]:
            m = sp[s]
            r, pc = evaluate(S[m][:, cols], Y[m][:, cols], th, W[m].reset_index(drop=True), taxon[cols], seen[cols])
            fp_untuned = int(pc.loc[~tuned, "fp"].sum()); fp_all = int(pc["fp"].sum())
            out[name][f"{rule}/{s}"] = {k: round(r[k], 3) for k in
                                        ["micro_F1", "macro_F1", "precision", "recall", "empty_windows_any_detection"]}
            out[name][f"{rule}/{s}"]["share_of_FP_from_untuned_classes"] = round(fp_untuned / max(fp_all, 1), 3)
            out[name][f"{rule}/{s}"]["test_classes_with_pos_but_untuned"] = int(((Y[m][:, cols].sum(0) > 0) & ~tuned).sum())
(res / "threshold_check.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
