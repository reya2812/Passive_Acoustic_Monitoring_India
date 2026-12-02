"""Quick win 1, variant 2: feature-level fusion ("stacking").

The linear head is refitted on [standardised Perch embedding (1536) | standardised Perch logits of the
Perch labels that map to IEN classes]. Same solver, positive weighting, L2 grid and val-cmAP selection
as Baseline A (b12). Classes unseen in training still get a constant score from any head, so for those
the score falls back to Perch's own logit when Perch has a label (as in b16).

Usage: python b17_stacking.py <repo_preprocessing_dir> <features_dir> <name_map.csv> <team_baselines_dir> <out_dir>
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import b12_team_baselines as b12  # noqa: E402
from b04_baseline1 import fit_logreg  # noqa: E402
from b16_fusion import source_thresholds  # noqa: E402

EVAL_ONLY = False


def main(repo, feat, map_csv, base, out):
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
    mu, sd = emb[tr].mean(0), emb[tr].std(0) + 1e-6
    lm, ls = lg[tr].mean(0), lg[tr].std(0) + 1e-6
    X = np.concatenate([(emb - mu) / sd, (lg - lm) / ls], 1).astype(np.float32)
    del emb
    seen = Y[tr].sum(0) > 0
    taxon = vocab["taxon_class"].to_numpy()
    print(f"stacked features: {X.shape[1]} = 1536 emb + {len(perch_cols)} Perch logits", flush=True)

    tune, fits, init = [], {}, None
    if EVAL_ONLY:
        hd = np.load(out / "head.npz"); prev = json.loads((out / "metrics.json").read_text())["setup"]["tune"]
        assert np.allclose(hd["mu"], mu) and np.allclose(hd["lm"], lm)
        fits[float(hd["l2"])] = (hd["W"], hd["b"]); tune = prev
        print("eval-only: reusing head.npz", flush=True)
    for l2 in ([] if EVAL_ONLY else sorted(b12.L2_GRID, reverse=True)):
        t0 = time.time()
        Wt, b, r = fit_logreg(X[tr], Y[tr], l2, init=init); init = r.x
        v = b12.cmap(X[va] @ Wt + b, Y[va])[0]
        tune.append(dict(l2=l2, val_cmAP=v, iters=int(r.nit), converged=bool(r.success), minutes=round((time.time() - t0) / 60, 1)))
        fits[l2] = (Wt, b); print("tune", tune[-1], flush=True)
    l2 = max(tune, key=lambda t: t["val_cmAP"])["l2"]
    Wt, b = fits[l2]
    H = X @ Wt + b
    # unseen-in-train classes: the head is constant, so use Perch's logit where it exists
    S = np.where((~seen & has_p)[None, :], P, H).astype(np.float32)
    S_head_only = H.astype(np.float32)

    th = source_thresholds(S[va], Y[va], P[va], has_p, seen)
    res = {"setup": {"features": int(X.shape[1]), "perch_logit_inputs": len(perch_cols), "l2": l2, "tune": tune},
           "Stack_A": {}, "Stack_A_head_only_cmAP": {}}
    rows = []
    for s in ["val", "test", "test_region"]:
        m = sp[s]
        r, pc = b12.evaluate(S[m], Y[m], th, W[m].reset_index(drop=True), taxon, seen)
        r["cmAP_on_perch_classes"] = b12.cmap(S[m], Y[m], np.flatnonzero(has_p))[0]
        for lab, msk in [("unseen_with_perch", ~seen & has_p), ("unseen_no_perch", ~seen & ~has_p)]:
            r[f"cmAP_{lab}"], r[f"n_{lab}"] = b12.cmap(S[m], Y[m], np.flatnonzero(msk))
        res["Stack_A"][s] = r
        res["Stack_A_head_only_cmAP"][s] = b12.cmap(S_head_only[m], Y[m])[0]
        pc.insert(0, "species", vocab["species_name"].str.split(" \\(").str[0].values)
        pc.insert(0, "split", s); pc.insert(0, "model", "Stack_A"); rows.append(pc)
        print(f"Stack_A {s}: cmAP {r['cmAP']:.3f} (head only {res['Stack_A_head_only_cmAP'][s]:.3f})", flush=True)

    # paired bootstrap against Baseline A and against the b16 late fusion, on all 362 classes
    st = np.load(base / "scores.npz"); fu = np.load(out.parent / "fusion" / "scores.npz")
    assert (st["window_id"] == W["window_id"].to_numpy().astype(str)).all()
    rng = np.random.default_rng(1404); files = W["file"].to_numpy()
    for s in ["test", "test_region"]:
        m = sp[s]
        res[f"bootstrap_{s}"] = {
            "Stack_minus_A": b12.bootstrap(st["A"][m].astype(np.float32), S[m], Y[m], files[m], rng),
            "Stack_minus_FusionA": b12.bootstrap(fu["Fusion_A"][m].astype(np.float32), S[m], Y[m], files[m], rng)}
        for k, v in res[f"bootstrap_{s}"].items():
            print(f"bootstrap {s} {k}: CI {np.round(v['B_minus_A_ci95'], 3)} P(>0) {v['P(B>A)']:.3f}", flush=True)
    pd.concat(rows).round(4).to_csv(out / "per_species.csv", index=False)
    np.savez_compressed(out / "scores.npz", Stack_A=S.astype(np.float16), window_id=W["window_id"].to_numpy().astype(str))
    np.savez(out / "head.npz", W=Wt, b=b, mu=mu, sd=sd, lm=lm, ls=ls, l2=l2)
    (out / "metrics.json").write_text(json.dumps(res, indent=2, default=float))
    print("DONE", flush=True)


if __name__ == "__main__":
    EVAL_ONLY = "--eval-only" in sys.argv
    main(*(Path(a) for a in sys.argv[1:6]))
