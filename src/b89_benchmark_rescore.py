"""Post hoc re-score (no new fitting): final model vs benchmarks on the SAME species set, with bootstrap CIs.

Perch alone only has scores for the 341 species in its vocabulary, so the fair head-to-head is on those 341
(set P). We also report everything on doc 56's Set I (B.inf) where the benchmark is defined there.
Systems: Perch alone (B.P), Baseline A head (B.H), LF-1 (B.LF), final model (S_L3_G.npy from amendment 6).
Metrics: cmAP val / test / Jharkhand; test - Perch bootstrap (500 resamples over recordings, seed 1404);
calibrated P / R / F1 on test and Jharkhand (b64 calibrate: Platt on val + one global threshold on val).

Usage: python b89_benchmark_rescore.py <repo> <tdir> <lfdir> <final_S.npy> <out.json>
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import b64_fitlib as L  # noqa: E402

repo, tdir, lfdir, fs, out = sys.argv[1:6]
B = L.Base(Path(repo), Path(tdir), Path(lfdir))
S = {"Perch": B.P, "BaselineA": B.H, "LF1": B.LF, "Final_L3_grid": np.load(fs).astype(np.float64)}
sets = {"P341": np.flatnonzero(B.has_p), "SetI": np.flatnonzero(B.inf)}
res = {"n_species": {k: int(len(v)) for k, v in sets.items()}, "sets": {}}
for sn, c in sets.items():
    r = {}
    for nm, s in S.items():
        if np.isnan(s[:, c][B.ev]).all(0).any():  # system has no score for some species in this set
            r[nm] = "undefined on this set"; continue
        e = {sp: L.cm(B, s, sp, c) for sp in ["val", "test", "test_region"]}
        if nm != "Perch" and not isinstance(r.get("Perch"), str):
            for sp in ["test", "test_region"]:
                e[f"{sp}_minus_Perch"] = L.diff(B, S["Perch"], s, sp, np.random.default_rng(L.SEED), c)
        cal = L.calibrate(B, s, c)
        e["calibrated"] = {sp: {k: cal[sp][k] for k in ["precision", "recall", "F1"]} for sp in ["test", "test_region"]}
        r[nm] = e
        print(sn, nm, json.dumps(e, default=float), flush=True)
    res["sets"][sn] = r
Path(out).write_text(json.dumps(res, indent=2, default=float))
print("DONE", flush=True)
