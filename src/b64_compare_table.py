"""Doc 48 WP1 + WP2: the full comparison table (the journey), with simple vs learnable ensembles.

Rows (test and test_region): Perch raw; Head A; LF-1; NONE (refit, left branch); simple left-branch ensemble;
refit + BirdNET (fallback); and, for each call source given (--calls name=dir, V5 kind):
  right branch only (per-call max logit, whole-clip Perch where no call),
  S1 simple mean of z-scored logits (P, H, Bmax), S2 simple max, S3 = S1 + z(BirdNET) on mapped birds,
  L1 learnable (b47 fit, val-picked lam), L1 + BirdNET.
Columns: cmAP (all scorable species), cmAP on the 341 Perch species, birds / frogs / mammals, CSR vs LF-1, and
detection metrics after one calibration step (hierarchical Platt on val + one global threshold).
WP2 rule (doc 48): LEARNABLE NEEDED if L1 - best(S1, S2) >= +0.01 with CI lo > 0 on test; else SIMPLE IS ENOUGH.

Usage: python b64_compare_table.py <repo> <team_baselines_dir> <learned_fusion_dir> <bn_dir> <out_dir> [--calls name=dir ...]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import b64_fitlib as L  # noqa: E402


def zs(B, X):
    """z-score each species column with train_fit mean / sd."""
    mu = np.nanmean(X[B.tr_rows], 0); sd = np.nanstd(X[B.tr_rows], 0) + 1e-6
    return (X - mu) / sd


def main():
    ap = argparse.ArgumentParser()
    for k in ["repo", "tdir", "lfdir", "bn", "out"]:
        ap.add_argument(k)
    ap.add_argument("--calls", nargs="*", default=[])
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    B = L.Base(Path(a.repo), Path(a.tdir), Path(a.lfdir)); rng = np.random.default_rng(L.SEED)
    p341 = np.flatnonzero(B.has_p)
    bn = B.kind(a.bn, "BN", fill="P"); bn_raw = B.kind(a.bn, "BN", fill=None)[0]
    zP, zH = zs(B, B.P), zs(B, B.Htr); zBN = zs(B, bn_raw)
    rows = {}                               # name -> (S, species cols for "own" metrics, note)
    rows["Perch alone (raw logits)"] = (B.P, p341, "Perch's 341 species")
    rows["Head A alone"] = (B.H, np.flatnonzero(B.inf), "")
    rows["LF-1 (current system)"] = (B.LF, np.flatnonzero(B.inf), "")
    lam, (v, S_none, _) = L.best(L.fit(B, []))
    rows["Left branch, learnable refit (NONE)"] = (S_none, np.flatnonzero(B.inf), f"lam {lam}")
    left_simple = np.nanmean(np.stack([zP, zH]), 0)
    rows["Left branch, simple mean of z-logits"] = (left_simple, np.flatnonzero(B.inf), "")
    lam, (v, S_bn, _) = L.best(L.fit(B, list(bn)))
    rows["Left branch + BirdNET, learnable (fallback)"] = (S_bn, np.flatnonzero(B.inf), f"lam {lam}")
    wp2 = {}
    for spec in a.calls:
        name, d = spec.split("=", 1)
        v5 = B.kind(d, "V5", fill="P"); zB = zs(B, v5[0])
        rows[f"[{name}] right branch only (per-call max)"] = (v5[0], p341, "Perch's 341 species")
        S1 = np.nanmean(np.stack([zP, zH, zB]), 0); S2 = np.nanmax(np.stack([zP, zH, zB]), 0)
        S3 = np.nanmean(np.stack([zP, zH, zB, zBN]), 0)
        rows[f"[{name}] two branches, simple mean (S1)"] = (S1, np.flatnonzero(B.inf), "")
        rows[f"[{name}] two branches, simple max (S2)"] = (S2, np.flatnonzero(B.inf), "")
        rows[f"[{name}] two branches + BirdNET, simple mean (S3)"] = (S3, np.flatnonzero(B.inf), "")
        lam, (v, S_l1, _) = L.best(L.fit(B, list(v5)))
        rows[f"[{name}] two branches, learnable (L1)"] = (S_l1, np.flatnonzero(B.inf), f"lam {lam}")
        lam, (v, S_l3, _) = L.best(L.fit(B, list(v5) + list(bn)))
        rows[f"[{name}] two branches + BirdNET, learnable (L3)"] = (S_l3, np.flatnonzero(B.inf), f"lam {lam}")
        bs = max([S1, S2], key=lambda X: L.cm(B, X, "val"))
        d_ = L.diff(B, bs, S_l1, "test", rng)
        wp2[name] = {"L1_minus_best_simple_test": d_, "region": L.diff(B, bs, S_l1, "test_region", rng),
                     "decision": "LEARNABLE NEEDED" if d_["diff"] >= 0.01 and d_["ci95"][0] > 0 else "SIMPLE IS ENOUGH"}
        print(name, "WP2:", wp2[name]["decision"], round(d_["diff"], 4), np.round(d_["ci95"], 3).tolist(), flush=True)
    res = {"rows": {}, "wp2": wp2}
    for nm, (S, cols, note) in rows.items():
        r = {"note": note}
        for s in ["val", "test", "test_region"]:
            r[f"cmAP_{s}"] = L.cm(B, S, s, cols)
            r[f"cmAP341_{s}"] = L.cm(B, S, s, p341)
        for t in ["Aves", "Amphibia", "Mammalia"]:
            r[f"test_{t}"] = L.cm(B, S, "test", np.intersect1d(cols, np.flatnonzero(B.tax4 == t)))
        for s in ["test", "test_region"]:
            r[f"vs_LF1_{s}"] = L.diff(B, B.LF, np.where(np.isnan(S), -30, S), s, rng, p341)
        r["CSR_vs_LF1"] = L.csr_diff(B, np.where(np.isnan(S), -30, S), B.LF, rng)
        r["calibrated"] = L.calibrate(B, S, cols)
        r["calibrated_341"] = L.calibrate(B, S, p341)
        res["rows"][nm] = r
        c = r["calibrated"]["test"]
        print(f"{nm:55s} test {r['cmAP_test']:.3f} (341: {r['cmAP341_test']:.3f})  region {r['cmAP_test_region']:.3f}  "
              f"P {c['precision']:.3f} R {c['recall']:.3f} F1 {c['F1']:.3f} emptyFA {c['empty_windows_with_detection']:.2f}  "
              f"CSR {r['CSR_vs_LF1']['diff']:+.3f}", flush=True)
    (out / "table.json").write_text(json.dumps(res, indent=2, default=float))
    md = ["| System | test cmAP | test cmAP (341 Perch spp) | Jharkhand | birds | frogs | mammals | precision | recall | F1 | empty-clip false alarms | CSR vs LF-1 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for nm, r in res["rows"].items():
        c = r["calibrated"]["test"]
        md.append(f"| {nm} | {r['cmAP_test']:.3f} | {r['cmAP341_test']:.3f} | {r['cmAP_test_region']:.3f} | "
                  f"{r['test_Aves']:.3f} | {r['test_Amphibia']:.3f} | {r['test_Mammalia']:.3f} | {c['precision']:.2f} | "
                  f"{c['recall']:.2f} | {c['F1']:.3f} | {c['empty_windows_with_detection']:.0%} | {r['CSR_vs_LF1']['diff']:+.3f} |")
    (out / "table.md").write_text("\n".join(md) + "\n")
    print("\n".join(md)); print("DONE")


if __name__ == "__main__":
    main()
