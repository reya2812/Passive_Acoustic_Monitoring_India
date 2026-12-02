"""Re-score Baseline 1 (07) with the v2 threshold rule from b12 — no refitting.

v2 rule: val max-F1 per class; a class with no val positive, or whose best val threshold fires on every
val window, falls back to score 0 for the logistic head (1b) and to the median tuned threshold for the
Perch logits (1a). (The "never seen in train" guard is a no-op here: 1b only covers species with >= 5
train windows.) Scores are recomputed in float32 from the saved head and the cached Perch features.

Usage: python b15_rescore_baseline1.py <win_dir> <feat_dir> <name_map.csv> <baseline1_dir> <out_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import b04_baseline1 as b  # noqa: E402

_orig = b.per_class_threshold
MODE = {"fallback": "median"}


def v2(Sv, Yv):
    th = _orig(Sv, Yv)
    has_val = (Yv == 1).sum(0) > 0
    fires_all = np.array([(Sv[Yv[:, j] >= 0, j] >= th[j]).all() for j in range(Sv.shape[1])])
    ok = has_val & ~fires_all
    fb = float(np.median(th[ok])) if MODE["fallback"] == "median" and ok.any() else 0.0
    MODE["n_fallback"] = int((~ok).sum()); MODE["n_fires_all"] = int((has_val & fires_all).sum())
    return np.where(ok, th, fb)


b.per_class_threshold = v2
win_dir, feat_dir, map_csv, b1, out = map(Path, sys.argv[1:6])
out.mkdir(parents=True, exist_ok=True)
nm = pd.read_csv(map_csv, dtype={"perch_idx": str}); nm["perch_idx"] = nm["perch_idx"].fillna("")
win, lab, emb, lg, col_of = b.load(win_dir, feat_dir, nm)
taxon_of = dict(zip(nm["class_key"], nm["taxon_class"]))
z = np.load(b1 / "scores.npz"); m = np.load(b1 / "logreg_model.npz")
vocab_1a = [int(c) if str(c).isdigit() else c for c in z["vocab_1a"].tolist()]
vocab_1b = [int(c) if str(c).isdigit() else c for c in z["vocab_1b"].tolist()]
pidx = dict(zip(nm["class_key"], nm["perch_idx"]))
S1a = np.zeros((len(win), len(vocab_1a)), np.float32)
for j, c in enumerate(vocab_1a):
    S1a[:, j] = lg[:, [col_of[int(i)] for i in pidx[c].split("|")]].max(1)
S1b = ((emb - m["mu"]) / m["sd"]) @ m["W"] + m["b"]
assert np.abs(S1a - z["S1a"].astype(np.float32)).max() < 0.05 and np.abs(S1b - z["S1b"].astype(np.float32)).max() < 0.05
shared = [c for c in vocab_1b if c in set(vocab_1a)]
res, info = {}, {}
for name, S, voc, fb in [("1a_perch_logits", S1a, vocab_1a, "median"), ("1b_logreg", S1b, vocab_1b, "zero")]:
    MODE["fallback"] = fb
    Y = b.label_matrix(win, lab, voc)
    res[name], _ = b.run_split_evals(name, S, Y, win, voc, taxon_of, out)
    info[name] = dict(fallback=fb, n_fallback=MODE["n_fallback"], n_fires_all=MODE["n_fires_all"], n_classes=len(voc))
    js = [voc.index(c) for c in shared]
    res[name + "_shared"], _ = b.run_split_evals(name + "_shared", S[:, js], Y[:, js], win, shared, taxon_of, out)
res["threshold_rule"] = info
(out / "metrics.json").write_text(json.dumps(res, indent=2, default=float))
old = json.loads((b1 / "metrics.json").read_text())
keys = ["macro_ap", "macro_f1", "micro_f1", "precision", "recall", "empty_windows_with_any_detection"]
rows = []
for name in ["1a_perch_logits", "1b_logreg", "1a_perch_logits_shared", "1b_logreg_shared"]:
    for s in ["val", "test", "test_region"]:
        for k in keys:
            rows.append(dict(model=name, split=s, metric=k, v1=old[name][s].get(k), v2=res[name][s].get(k)))
        for sub in ["single", "overlap"]:
            for k in ["precision", "recall", "micro_f1"]:
                rows.append(dict(model=name, split=s, metric=f"{sub}.{k}", v1=old[name][s][sub][k], v2=res[name][s][sub][k]))
d = pd.DataFrame(rows); d["changed"] = (d.v1 - d.v2).abs() > 5e-4
d.to_csv(out / "v1_vs_v2.csv", index=False)
print(json.dumps(info, indent=1))
print(d[d.changed].round(3).to_string(index=False) if d.changed.any() else "no metric changed")
