"""Doc 57 amendment 4: fixed-grid crops instead of a detector.

make: writes grid boxes files (window_id, box_id, t0, t1, f_low, f_high) for every window in the b41/b46 subset:
      G1 = 1 s crops, hop 0.5 s (9 per window); G2 = 2 s crops, hop 1 s (4 per window).
run:  per-window max / mean of crop logits -> b47 L1 fit (lam on val); grid picked on val (G*); L3 (+ BirdNET) for G*,
      UNION-F1 (D_all) and G* + UNION-F1; rule KEEP if test L1(G*) - NONE >= +0.01 with CI lo > 0.

Usage: python b83_grid.py make <repo> <out_dir>
       python b83_grid.py run <repo> <tdir> <lfdir> <bn_dir> <g1_dir> <g2_dir> <union_dir> <out>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
GRIDS = {"G1": (1.0, 0.5), "G2": (2.0, 1.0)}


def make(repo, out):
    repo = Path(repo).resolve(); sys.path.insert(0, str(repo))
    import b12_team_baselines as b12
    from b41_split_scores import window_subset
    W, _, _ = b12.load_windows(repo)
    wids = window_subset(W).window_id.to_numpy()
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    for g, (ln, hop) in GRIDS.items():
        starts = np.arange(0, 5 - ln + 1e-9, hop)
        rows = [(w, f"{g}_{i}_{j}", s, s + ln, 0.0, 16000.0) for i, w in enumerate(wids) for j, s in enumerate(starts)]
        pd.DataFrame(rows, columns=["window_id", "box_id", "t0", "t1", "f_low", "f_high"]).to_csv(out / f"{g}_boxes.csv", index=False)
        print(g, len(wids), "windows", len(rows), "crops", flush=True)


def run(repo, tdir, lfdir, bdir, g1, g2, ud, out):
    import b64_fitlib as L
    from b70_degraded_oracle import load_boxes, aggregate, fill
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    B = L.Base(Path(repo), Path(tdir), Path(lfdir)); rng = np.random.default_rng(L.SEED)
    pos = {w: i for i, w in enumerate(B.wid)}

    def feats(d):
        Z = load_boxes(d); wi = np.array([pos[w] for w in Z["wid"]])
        mx, mn, cnt = aggregate(B, wi, Z["P"], np.ones(len(wi), bool))
        return [fill(B, mx), fill(B, mn)], int((cnt > 0).sum())

    F = {}
    for nm, d in [("G1", g1), ("G2", g2), ("D", ud)]:
        F[nm], nw = feats(d); print(nm, "windows with crops", nw, flush=True)
    bn = list(B.kind(bdir, "BN", fill="P"))
    S, lam = {}, {}

    def go(nm, ex):
        lam[nm], (v, s, _) = L.best(L.fit(B, ex)); S[nm] = s
        np.save(out / f"S_{nm}.npy", s.astype(np.float32))
        print(f"{nm}: lam {lam[nm]} val {v:.4f} test {L.cm(B, s, 'test'):.4f} region {L.cm(B, s, 'test_region'):.4f}", flush=True)

    go("NONE", [])
    go("L1_G1", F["G1"]); go("L1_G2", F["G2"])
    gs = max(["G1", "G2"], key=lambda g: L.cm(B, S[f"L1_{g}"], "val"))
    print("picked on val:", gs, flush=True)
    go("L1_D", F["D"]); go("L1_G+D", F[gs] + F["D"])
    go("L3_D", F["D"] + bn); go("L3_G", F[gs] + bn); go("L3_G+D", F[gs] + F["D"] + bn)
    res = {"picked_grid": gs, "lam": lam, "sets": {}}
    for nm, s in S.items():
        r = {"val": L.cm(B, s, "val"), "test": L.cm(B, s, "test"), "region": L.cm(B, s, "test_region")}
        if nm != "NONE":
            r["test_minus_NONE"] = L.diff(B, S["NONE"], s, "test", rng)
            r["region_minus_NONE"] = L.diff(B, S["NONE"], s, "test_region", rng)
        res["sets"][nm] = r
    d = res["sets"][f"L1_{gs}"]["test_minus_NONE"]
    res["rule"] = {"G_minus_NONE_test": d, "decision": "KEEP" if d["diff"] >= 0.01 and d["ci95"][0] > 0 else "NOT KEPT"}
    res["vs_union"] = {k: {"test": L.diff(B, S[a], S[b], "test", rng), "region": L.diff(B, S[a], S[b], "test_region", rng),
                           "val": L.cm(B, S[b], "val") - L.cm(B, S[a], "val")}
                       for k, a, b in [("L1_G-D", "L1_D", f"L1_{gs}"), ("L1_G+D-D", "L1_D", "L1_G+D"),
                                       ("L3_G-D", "L3_D", "L3_G"), ("L3_G+D-D", "L3_D", "L3_G+D")]}
    allc = np.flatnonzero(B.inf)
    res["calibrated_test"] = {nm: L.calibrate(B, S[nm], allc)["test"] for nm in ["L3_D", "L3_G", "L3_G+D"]}
    best3 = max(["L3_D", "L3_G", "L3_G+D"], key=lambda k: res["sets"][k]["val"])
    res["final_model_by_val"] = best3
    (out / "report.json").write_text(json.dumps(res, indent=2, default=float))
    print("set       val     test    region  test-NONE [CI]")
    for nm, r in res["sets"].items():
        t = r.get("test_minus_NONE", {"diff": 0.0, "ci95": [0, 0]})
        print(f"{nm:9s} {r['val']:.4f}  {r['test']:.4f}  {r['region']:.4f}  {t['diff']:+.4f} {np.round(t['ci95'], 3).tolist()}")
    print("vs UNION-F1:", json.dumps(res["vs_union"], default=float))
    print("calibrated:", json.dumps(res["calibrated_test"], default=float))
    print("rule:", res["rule"]["decision"], "| final model by val:", best3, "| DONE", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make(*sys.argv[2:4])
    else:
        run(*sys.argv[2:10])
