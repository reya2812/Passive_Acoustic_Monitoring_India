"""Doc 57 amendment 5 (fit + report): Bird MixIT source features -> b47 L1 / L3 fits.

Per window: max and mean over separated sources of Perch logits (windows without separation -> whole-clip Perch).
4 vs 8 sources picked on val L1 (M*). L3 = + BirdNET. Descriptive: M* + UNION-F1, M* + grid (val-picked grid of
amendment 4, if its report exists). Rule: KEEP if test L1(M*) - NONE >= +0.01 with CI lo > 0.
Final-model candidate by val among L3_D, L3_G (amendment 4), L3_M, L3_M+D, L3_M+G.

Usage: python b85_mixit_fit.py <repo> <tdir> <lfdir> <bn_dir> <mix4_dir> <mix8_dir> <union_dir> <grid_res_dir> <out>
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import b64_fitlib as L  # noqa: E402
from b70_degraded_oracle import load_boxes, aggregate, fill  # noqa: E402


def mix_feats(B, d):
    fs = sorted(Path(d).glob("MIX_shard*_part*.npz")); assert fs, d
    pos = {w: i for i, w in enumerate(B.wid)}
    n, C = len(B.wid), B.P.shape[1]
    mx = np.full((n, C), np.nan, np.float32); mn = mx.copy(); got = 0
    for f in fs:
        z = np.load(f); wi = np.array([pos[w] for w in z["wid"]]); P = z["P"].astype(np.float32)
        mx[wi] = P.max(1); mn[wi] = P.mean(1); got += len(wi)
    return [fill(B, mx), fill(B, mn)], got


def main():
    repo, tdir, lfdir, bdir, m4, m8, ud, gres, out = sys.argv[1:10]
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    B = L.Base(Path(repo), Path(tdir), Path(lfdir)); rng = np.random.default_rng(L.SEED)
    C = np.flatnonzero(B.inf)  # doc 56 species set (amendment 6 correction)
    pos = {w: i for i, w in enumerate(B.wid)}

    def box_feats(d):
        Z = load_boxes(d); wi = np.array([pos[w] for w in Z["wid"]])
        mx, mn, _ = aggregate(B, wi, Z["P"], np.ones(len(wi), bool))
        return [fill(B, mx), fill(B, mn)]

    F = {}
    F["M4"], n4 = mix_feats(B, m4); F["M8"], n8 = mix_feats(B, m8)
    print("windows separated:", n4, n8, flush=True)
    F["D"] = box_feats(ud)
    gpick = None
    rp = Path(gres) / "report.json"
    if rp.exists():
        gpick = json.loads(rp.read_text())["picked_grid"]
        F["G"] = box_feats(str(Path(gres).parent / f"emb_{gpick}"))
    bn = list(B.kind(bdir, "BN", fill="P"))
    S, lam = {}, {}

    def go(nm, ex):
        lam[nm], (v, s, _) = L.best(L.fit(B, ex)); S[nm] = s
        np.save(out / f"S_{nm}.npy", s.astype(np.float32))
        print(f"{nm}: lam {lam[nm]} val {v:.4f} test {L.cm(B, s, 'test', C):.4f} region {L.cm(B, s, 'test_region', C):.4f}", flush=True)

    go("NONE", []); go("L1_M4", F["M4"]); go("L1_M8", F["M8"])
    ms = max(["M4", "M8"], key=lambda m: L.cm(B, S[f"L1_{m}"], "val", C))
    print("picked on val:", ms, flush=True)
    M = F[ms]
    go("L1_D", F["D"]); go("L1_M+D", M + F["D"])
    go("L3_D", F["D"] + bn); go("L3_M", M + bn); go("L3_M+D", M + F["D"] + bn)
    if gpick:
        go("L1_M+G", M + F["G"]); go("L3_G", F["G"] + bn); go("L3_M+G", M + F["G"] + bn)
    res = {"picked_sources": ms, "picked_grid": gpick, "lam": lam, "sets": {}}
    for nm, s in S.items():
        r = {"val": L.cm(B, s, "val", C), "test": L.cm(B, s, "test", C), "region": L.cm(B, s, "test_region", C)}
        if nm != "NONE":
            r["test_minus_NONE"] = L.diff(B, S["NONE"], s, "test", rng, C)
            r["region_minus_NONE"] = L.diff(B, S["NONE"], s, "test_region", rng, C)
        res["sets"][nm] = r
    d = res["sets"][f"L1_{ms}"]["test_minus_NONE"]
    res["rule"] = {"M_minus_NONE_test": d, "decision": "KEEP" if d["diff"] >= 0.01 and d["ci95"][0] > 0 else "NOT KEPT"}
    pairs = [("L1_M-D", "L1_D", f"L1_{ms}"), ("L1_M+D-D", "L1_D", "L1_M+D"), ("L3_M-D", "L3_D", "L3_M"), ("L3_M+D-D", "L3_D", "L3_M+D")]
    if gpick:
        pairs += [("L3_M+G-D", "L3_D", "L3_M+G"), ("L3_G-D", "L3_D", "L3_G")]
    res["vs_union"] = {k: {"test": L.diff(B, S[a], S[b], "test", rng, C), "region": L.diff(B, S[a], S[b], "test_region", rng, C),
                           "val": L.cm(B, S[b], "val", C) - L.cm(B, S[a], "val", C)} for k, a, b in pairs}
    l3 = [k for k in S if k.startswith("L3_")]
    allc = np.flatnonzero(B.inf)
    res["calibrated_test"] = {nm: L.calibrate(B, S[nm], allc)["test"] for nm in l3}
    res["final_model_by_val"] = max(l3, key=lambda k: res["sets"][k]["val"])
    (out / "report.json").write_text(json.dumps(res, indent=2, default=float))
    print("set       val     test    region  test-NONE [CI]")
    for nm, r in res["sets"].items():
        t = r.get("test_minus_NONE", {"diff": 0.0, "ci95": [0, 0]})
        print(f"{nm:9s} {r['val']:.4f}  {r['test']:.4f}  {r['region']:.4f}  {t['diff']:+.4f} {np.round(t['ci95'], 3).tolist()}")
    print("vs UNION-F1:", json.dumps(res["vs_union"], default=float))
    print("calibrated:", json.dumps(res["calibrated_test"], default=float))
    print("rule:", res["rule"]["decision"], "| final model by val:", res["final_model_by_val"], "| DONE", flush=True)


if __name__ == "__main__":
    main()
