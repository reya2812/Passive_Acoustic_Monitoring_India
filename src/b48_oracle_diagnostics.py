"""Doc 31 diagnostics (reported, not part of the decision): where does the oracle V5 gain come from?
1. per-taxon cmAP, pick vs LF-1, test and test_region;
2. leak check: cmAP restricted to windows WITH boxes (box presence cannot help ranking there), and to windows WITHOUT
   boxes (box branch = whole clip there, so any change is weight changes only).
Usage: python b48_oracle_diagnostics.py <repo> <team_baselines_dir> <learned_fusion_dir> <box_scores_dir> <eval_dir>
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import b12_team_baselines as b12
from b16_fusion import TAXA4
from b42_split_ensemble import load_kind

repo, tdir, lfdir, bdir, edir = (Path(a) for a in sys.argv[1:6])
W, Y, vocab = b12.load_windows(repo)
wid = W.window_id.to_numpy().astype(str)
LF = np.load(lfdir / "scores.npz")["LF1"].astype(np.float64)
S = np.load(edir / "pick_scores.npz")["S"].astype(np.float64)
mx, _ = load_kind(bdir, "V5", wid)
fcols = np.load(lfdir / "params.npz")["fcols"]
hasbox = ~np.isnan(mx[:, fcols[0]])
taxon = vocab.taxon_class.to_numpy(); tax4 = np.where(np.isin(taxon, TAXA4[:3]), taxon, "other")
files = W.file.to_numpy(); rng = np.random.default_rng(1404); out = {}
for s in ["test", "test_region"]:
    m0 = (W.split == s).to_numpy()
    for name, m in [("all", m0), ("with_boxes", m0 & hasbox), ("without_boxes", m0 & ~hasbox)]:
        a, n = b12.cmap(LF[m], Y[m]); b, _ = b12.cmap(S[m], Y[m])
        bt = b12.bootstrap(LF[m], S[m], Y[m], files[m], rng)
        out[f"{s}_{name}"] = {"n_windows": int(m.sum()), "n_species": n, "LF1": a, "V5": b, "diff": b - a,
                              "ci95": bt["B_minus_A_ci95"]}
        for t in TAXA4[:3]:
            cols = np.flatnonzero(tax4 == t)
            a_, n_ = b12.cmap(LF[m], Y[m], cols); b_, _ = b12.cmap(S[m], Y[m], cols)
            if n_:
                out[f"{s}_{name}"][t] = {"n_species": n_, "LF1": a_, "V5": b_, "diff": b_ - a_}
(edir / "diagnostics.json").write_text(json.dumps(out, indent=2, default=float))
for k, v in out.items():
    print(f"{k:28s} n={v['n_windows']:5d} spp={v['n_species']:3d}  LF1 {v['LF1']:.3f}  V5 {v['V5']:.3f}  "
          f"diff {v['diff']:+.3f} {np.round(v['ci95'], 3).tolist()}  " +
          "  ".join(f"{t[:4]} {v[t]['diff']:+.3f}({v[t]['n_species']})" for t in TAXA4[:3] if t in v))
