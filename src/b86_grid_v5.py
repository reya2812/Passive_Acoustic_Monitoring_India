"""Doc 57 amendment 6: the G1 grid (amendment 4) in the final model's V5 pipeline.

Fits (b64_fitlib, kind V5, lam on val): NONE, L1_D, L1_G, L3_D, L3_G, L3_G+D (D = UNION-F1 V5 scores).
Rule: KEEP if test L1_G - NONE >= +0.01 with CI lo > 0. Final model = best val among L3_D, L3_G, L3_G+D.

Usage: python b86_grid_v5.py <repo> <tdir> <lfdir> <bn_dir> <union_scores> <grid_scores> <out>
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import b64_fitlib as L  # noqa: E402


def main():
    repo, tdir, lfdir, bdir, ud, gd, out = sys.argv[1:8]
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    B = L.Base(Path(repo), Path(tdir), Path(lfdir)); rng = np.random.default_rng(L.SEED)
    D = list(B.kind(ud, "V5", fill="P")); G = list(B.kind(gd, "V5", fill="P")); bn = list(B.kind(bdir, "BN", fill="P"))
    S, lam = {}, {}

    def go(nm, ex):
        lam[nm], (v, s, _) = L.best(L.fit(B, ex)); S[nm] = s
        np.save(out / f"S_{nm}.npy", s.astype(np.float32))
        print(f"{nm}: lam {lam[nm]} val {v:.4f} test {L.cm(B, s, 'test'):.4f} region {L.cm(B, s, 'test_region'):.4f}", flush=True)

    go("NONE", []); go("L1_D", D); go("L1_G", G); go("L3_D", D + bn); go("L3_G", G + bn); go("L3_G+D", G + D + bn)
    res = {"lam": lam, "sets": {}}
    for nm, s in S.items():
        r = {"val": L.cm(B, s, "val"), "test": L.cm(B, s, "test"), "region": L.cm(B, s, "test_region")}
        if nm != "NONE":
            r["test_minus_NONE"] = L.diff(B, S["NONE"], s, "test", rng)
            r["CSR_vs_LF1"] = L.csr_diff(B, np.where(np.isnan(s), -30, s), B.LF, rng)
        res["sets"][nm] = r
    d = res["sets"]["L1_G"]["test_minus_NONE"]
    res["rule"] = {"G_minus_NONE_test": d, "decision": "KEEP" if d["diff"] >= 0.01 and d["ci95"][0] > 0 else "NOT KEPT"}
    res["vs_union"] = {k: {"test": L.diff(B, S[a], S[b], "test", rng), "region": L.diff(B, S[a], S[b], "test_region", rng),
                           "val": L.cm(B, S[b], "val") - L.cm(B, S[a], "val")}
                       for k, a, b in [("L1_G-D", "L1_D", "L1_G"), ("L3_G-D", "L3_D", "L3_G"), ("L3_G+D-D", "L3_D", "L3_G+D")]}
    allc = np.flatnonzero(B.inf)
    res["calibrated_test"] = {nm: L.calibrate(B, S[nm], allc)["test"] for nm in ["L3_D", "L3_G", "L3_G+D"]}
    res["final_model_by_val"] = max(["L3_D", "L3_G", "L3_G+D"], key=lambda k: res["sets"][k]["val"])
    (out / "report.json").write_text(json.dumps(res, indent=2, default=float))
    print("set       val     test    region  test-NONE [CI]   CSR")
    for nm, r in res["sets"].items():
        t = r.get("test_minus_NONE", {"diff": 0.0, "ci95": [0, 0]}); c = r.get("CSR_vs_LF1", {"diff": 0.0})
        print(f"{nm:9s} {r['val']:.4f}  {r['test']:.4f}  {r['region']:.4f}  {t['diff']:+.4f} {np.round(t['ci95'], 3).tolist()}  {c['diff']:+.3f}")
    print("vs UNION-F1:", json.dumps(res["vs_union"], default=float))
    print("calibrated:", json.dumps(res["calibrated_test"], default=float))
    print("rule:", res["rule"]["decision"], "| final model by val:", res["final_model_by_val"], "| DONE", flush=True)


if __name__ == "__main__":
    main()
