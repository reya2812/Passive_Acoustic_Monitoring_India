"""PU in the full system (doc 13): refit the pilot-1 PU head (real labels, c = 0.3 as picked on val in b20) and
write a 'base' directory in the same format as results/team_baselines, so b16 (fusion) and b18 (calibration) run
UNCHANGED with the PU head in the slot of head A.

Slot A = PU head; slot B = Baseline A (naive) head, copied unchanged. b16's "Fusion_B_minus_Fusion_A" bootstrap
is then Fusion(naive) - Fusion(PU), a direct paired comparison.

Usage: python b23_pu_refit.py <repo_preprocessing_dir> <features_dir> <name_map.csv> <team_baselines_dir> <pilot1_dir> <out_base_dir>
"""
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import b12_team_baselines as b12  # noqa: E402
from b20_pu_pilot import fit  # noqa: E402

C = 0.3


def main(repo, feat, map_csv, base, p1, out):
    out.mkdir(parents=True, exist_ok=True)
    W, Y, vocab = b12.load_windows(repo)
    nm = pd.read_csv(map_csv, dtype={"perch_idx": str})
    pidx = dict(zip(nm["class_key"], nm["perch_idx"].fillna("")))
    perch_cols = sorted({int(i) for s in [pidx.get(k, "") for k in vocab["species_key"]] if s for i in s.split("|")})
    emb, _, _ = b12.load_A(feat, W, perch_cols)
    sp = {s: (W["split"] == s).to_numpy() for s in b12.SPLITS}
    tr = sp["train"]
    mu, sd = emb[tr].mean(0), emb[tr].std(0) + 1e-6
    h = np.load(base / "heads.npz")
    assert np.allclose(h["mu"], mu) and np.allclose(h["sd"], sd)
    X = ((emb - mu) / sd).astype(np.float32); del emb
    files = W["file"].to_numpy()

    # target sets, exactly as b20
    bx = pd.read_csv(repo / "data/processed/boxes_a.csv", low_memory=False, usecols=["file", "species_key", "is_species"])
    ci = dict(zip(vocab["species_key"].astype(int), vocab["class_idx"]))
    bx = bx[bx["is_species"].astype(bool) & bx["species_key"].notna()]
    bx["j"] = bx["species_key"].astype(int).map(ci)
    tgt = bx.dropna(subset=["j"]).groupby("file")["j"].apply(lambda s: sorted(set(int(x) for x in s))).to_dict()
    uf = np.unique(files); fpos = {f: i for i, f in enumerate(uf)}
    TF = np.zeros((len(uf), len(vocab)), bool)
    for f, js in tgt.items():
        if f in fpos:
            TF[fpos[f], js] = True
    T = TF[np.array([fpos[f] for f in files])]
    Ytr, Ttr = Y[tr], T[tr]
    qq = np.array([Ytr[Ttr[:, j], j].mean() if Ttr[:, j].any() else 0 for j in range(Y.shape[1])], np.float32)

    t0 = time.time()
    Wp, bp, r = fit(X[tr], Ytr, Ttr, "pu", pi=C * qq)
    S = X @ Wp + bp
    info = {"c": C, "iters": int(r.nit), "conv": bool(r.success), "min": round((time.time() - t0) / 60, 1)}
    # reproducibility: must match the pilot's stored PU scores (float16)
    ref = np.load(p1 / "scores.npz")["real_pu"].astype(np.float32)
    info["max_abs_diff_vs_pilot"] = float(np.abs(S - ref).max())
    info["test_cmAP"] = b12.cmap(S[sp["test"]], Y[sp["test"]])[0]
    print(info, flush=True)
    assert info["max_abs_diff_vs_pilot"] < 0.1, info

    np.savez(out / "heads.npz", WA=Wp, bA=bp, WB=h["WA"], bB=h["bA"], mu=h["mu"], sd=h["sd"], l2A=h["l2A"], l2B=h["l2A"])
    st = np.load(base / "scores.npz")
    np.savez_compressed(out / "scores.npz", A=S.astype(np.float16), B=st["A"], Perch_logits=st["Perch_logits"],
                        window_id=st["window_id"], split=st["split"])
    np.save(out / "targets.npy", T)
    (out / "refit.json").write_text(json.dumps({**info, "slot_A": "PU head (c=0.3)", "slot_B": "Baseline A naive head"}, indent=2))
    print("DONE", flush=True)


if __name__ == "__main__":
    main(*(Path(a) for a in sys.argv[1:7]))
