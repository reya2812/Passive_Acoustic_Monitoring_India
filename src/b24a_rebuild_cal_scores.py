"""Rebuild the calibrated Fusion scores from a b18 run's saved Platt parameters (platt_Fusion_A.npz), without
waiting for b18's slow reporting bootstraps. Same steps as b18: fusion with the b16 val-picked weights, Platt
apply, global threshold picked on val. Writes scores.npz + metrics.json (Fusion_A_global_p) in b18's format.

Usage: python b24a_rebuild_cal_scores.py <repo_preprocessing_dir> <features_dir> <name_map.csv> <base_dir> <fusion_dir> <cal_dir> <out_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import b12_team_baselines as b12  # noqa: E402
from b16_fusion import TAXA4, fuse  # noqa: E402
from b18_calibration import apply, global_threshold  # noqa: E402


def main(repo, feat, map_csv, base, fdir, cdir, out):
    out.mkdir(parents=True, exist_ok=True)
    W, Y, vocab = b12.load_windows(repo)
    nm = pd.read_csv(map_csv, dtype={"perch_idx": str})
    pidx = dict(zip(nm["class_key"], nm["perch_idx"].fillna("")))
    perch_of = [pidx.get(k, "") for k in vocab["species_key"]]
    perch_cols = sorted({int(i) for s in perch_of if s for i in s.split("|")})
    col_of = {c: j for j, c in enumerate(perch_cols)}
    emb, lg, _ = b12.load_A(feat, W, perch_cols)
    P = np.full((len(W), len(vocab)), np.nan, np.float32)
    for j, s in enumerate(perch_of):
        if s:
            P[:, j] = lg[:, [col_of[int(i)] for i in s.split("|")]].max(1)
    has_p = np.array([bool(s) for s in perch_of])
    sp = {s: (W["split"] == s).to_numpy() for s in b12.SPLITS}
    tr, va = sp["train"], sp["val"]
    h = np.load(base / "heads.npz")
    H = ((emb - h["mu"]) / h["sd"]) @ h["WA"] + h["bA"]
    del emb
    seen = Y[tr].sum(0) > 0
    taxon = vocab["taxon_class"].to_numpy()
    tax4 = np.where(np.isin(taxon, TAXA4[:3]), taxon, "other")
    fm = json.loads((fdir / "metrics.json").read_text())
    assert fm["picked"]["A"] == "A_raw_taxon"
    wt = np.array([fm["val_search"]["A_raw_taxon"]["per_taxon"][t]["w"] for t in tax4], np.float32)
    F = fuse(P, H, wt, has_p, seen, "raw", None)
    vf = b12.cmap(F[va], Y[va])[0]
    assert abs(vf - fm["val_search"]["A_raw_taxon"]["val_cmAP"]) < 1e-6, vf
    pl = np.load(cdir / "platt_Fusion_A.npz")
    Z = apply(F, pl["alpha"], pl["b"])
    info = seen | has_p
    pg = global_threshold(Z[va], Y[va], np.flatnonzero(info))
    print({"val_fusion_cmAP": vf, "global_p": pg, "lam": float(pl["lam"]),
           "test_cmAP": b12.cmap(Z[sp["test"]], Y[sp["test"]])[0]}, flush=True)
    np.savez_compressed(out / "scores.npz", Fusion_A_cal=Z.astype(np.float32),
                        window_id=W["window_id"].to_numpy().astype(str), split=W["split"].to_numpy().astype(str))
    (out / "metrics.json").write_text(json.dumps({"Fusion_A_global_p": pg, "rebuilt_from": str(cdir)}, indent=2))
    print("DONE", flush=True)


if __name__ == "__main__":
    main(*(Path(a) for a in sys.argv[1:8]))
