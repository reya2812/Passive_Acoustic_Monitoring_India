"""PU in the full system (doc 13): paired comparison of the doc 11 system (Fusion(A) + hierarchical Platt + global
threshold) against the same pipeline with the PU head in place of head A (b23 -> b16 -> b18, code unchanged).

Each system uses its own val-picked fusion weights, Platt parameters and global threshold.
Paired bootstrap over recordings (500, seed 1404).

Usage: python b24_pu_system_compare.py <repo_preprocessing_dir> <name_map.csv> <cal_doc11_dir> <cal_pu_dir> <pu_base_dir> <out_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import b12_team_baselines as b12  # noqa: E402
from b18_calibration import paired_boot, within_window  # noqa: E402
from b20_pu_pilot import boot, cmap_masked  # noqa: E402


def det_metrics(Z, Y, th, cols):
    D = Z[:, cols] > th
    Yc = Y[:, cols].astype(bool)
    tp, fp, fn = (D & Yc).sum(), (D & ~Yc).sum(), (~D & Yc).sum()
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    empty = Y.sum(1) == 0
    return {"precision": float(p), "recall": float(r), "micro_F1": float(2 * p * r / max(p + r, 1e-12)),
            "empty_FP": float(D[empty].any(1).mean()) if empty.any() else np.nan}


def main(repo, map_csv, c11, cpu, pub, out):
    out.mkdir(parents=True, exist_ok=True)
    W, Y, vocab = b12.load_windows(repo)
    nm = pd.read_csv(map_csv, dtype={"perch_idx": str})
    pidx = dict(zip(nm["class_key"], nm["perch_idx"].fillna("")))
    has_p = np.array([bool(pidx.get(k, "")) for k in vocab["species_key"]])
    sp = {s: (W["split"] == s).to_numpy() for s in b12.SPLITS}
    seen = Y[sp["train"]].sum(0) > 0
    cols = np.flatnonzero(seen | has_p)
    T = np.load(pub / "targets.npy")
    files = W["file"].to_numpy()
    sys_ = {}
    for name, d in [("doc11", c11), ("PU", cpu)]:
        z = np.load(d / "scores.npz")
        assert (z["window_id"] == W["window_id"].to_numpy().astype(str)).all()
        pg = json.loads((d / "metrics.json").read_text())["Fusion_A_global_p"]
        sys_[name] = (z["Fusion_A_cal"].astype(np.float32), float(np.log(pg / (1 - pg))), pg)
    res = {"global_p": {k: v[2] for k, v in sys_.items()}}
    rng = np.random.default_rng(1404)
    (Za, tha, _), (Zb, thb, _) = sys_["doc11"], sys_["PU"]
    for s in ["val", "test", "test_region"]:
        m = sp[s]
        r = {}
        for name, (Z, th, _) in sys_.items():
            r[name] = {"cmAP": b12.cmap(Z[m], Y[m])[0], "target_cmAP": cmap_masked(Z[m], Y[m], T[m])[0],
                       "top1": within_window(Z[m], Y[m])[0], **det_metrics(Z[m], Y[m], th, cols)}
        if s != "val":
            ones = np.ones_like(T[m])
            r["PU_minus_doc11"] = {
                "cmAP": boot(Za[m], Zb[m], Y[m], ones, files[m], rng),
                "target_cmAP": boot(Za[m], Zb[m], Y[m], T[m], files[m], rng),
                "micro_F1_ci95_P>0": paired_boot_f1(Za[m], Zb[m], Y[m], files[m], tha, thb, cols, rng),
                "top1_ci95_P>0": paired_boot(lambda Z_, Y_: within_window(Z_, Y_)[0], Za[m], Zb[m], Y[m], files[m], rng)}
        res[s] = r
        print(s, json.dumps(r, default=float), flush=True)
    (out / "metrics.json").write_text(json.dumps(res, indent=2, default=float))
    print("DONE", flush=True)


def paired_boot_f1(Za, Zb, Y, files, tha, thb, cols, rng, n=500):
    uf, inv = np.unique(files, return_inverse=True); out = []
    for _ in range(n):
        idx = np.concatenate([np.flatnonzero(inv == i) for i in rng.integers(len(uf), size=len(uf))])
        out.append(det_metrics(Zb[idx], Y[idx], thb, cols)["micro_F1"] - det_metrics(Za[idx], Y[idx], tha, cols)["micro_F1"])
    o = np.array(out)
    return [float(np.percentile(o, 2.5)), float(np.percentile(o, 97.5)), float(np.mean(o > 0))]


if __name__ == "__main__":
    main(*(Path(a) for a in sys.argv[1:7]))
