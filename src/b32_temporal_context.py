"""Doc 19: temporal context across neighbouring windows on top of the learned fusion LF-1 (doc 17).

s'_j(t) = th0 s + th1 nb + th2 rmax + th3 rmean + g, where s = LF-1 logit, nb = max over the windows 5 s before/after,
rmax / rmean = max / mean over all other windows of the recording (missing -> s itself). Scores only, no labels.
Fitted on train (5 s grid only; honest base scores built from out-of-fold head logits), balanced BCE.
  T1  one theta per group (taxon x source); Perch-only species use their taxon's fused-group theta.
  T2  per-species theta shrunk to the group's theta, lam in LAMS.
Val picks T1 vs T2(lam) by val cmAP. Decision vs LF-1 by cmAP (paired bootstrap over recordings), see doc 19.

Usage: python b32_temporal_context.py <repo_preprocessing_dir> <team_baselines_dir> <fusion_dir> <learned_fusion_dir> <out_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).parent))
import b12_team_baselines as b12  # noqa: E402
from b16_fusion import TAXA4  # noqa: E402

SEED = 1404
LAMS = [0.01, 0.1, 1.0, 10.0]
NF = 4  # s, nb, rmax, rmean (+ bias)


def log_(f):
    def log(s):
        print(s, flush=True); f.write(s + "\n"); f.flush()
    return log


def context_feats(S, files, starts):
    """S [n, K] scores of one set of windows. Returns nb, rmax, rmean [n, K] (missing -> S)."""
    n, K = S.shape
    nb, rmax, rmean = S.copy(), S.copy(), S.copy()
    key = {(f, round(t, 3)): i for i, (f, t) in enumerate(zip(files, starts))}
    prv = np.array([key.get((f, round(t - 5.0, 3)), -1) for f, t in zip(files, starts)])
    nxt = np.array([key.get((f, round(t + 5.0, 3)), -1) for f, t in zip(files, starts)])
    both = np.full((n, K), -np.inf)
    for arr in (prv, nxt):
        h = arr >= 0
        both[h] = np.maximum(both[h], S[arr[h]])
    h = np.isfinite(both[:, 0])
    nb[h] = both[h]
    uf, inv = np.unique(files, return_inverse=True)
    for g in range(len(uf)):
        idx = np.flatnonzero(inv == g)
        if len(idx) < 2:
            continue
        X = S[idx]
        o = np.sort(X, 0)
        m1, m2 = o[-1], o[-2]
        rmax[idx] = np.where(X >= m1, m2, m1)
        rmean[idx] = (X.sum(0) - X) / (len(idx) - 1)
    return nb, rmax, rmean


def design(S, nb, rmax, rmean, cols):
    """[n*len(cols), NF+1] stacked features for the given columns (row-major: window, then column)."""
    Z = np.stack([S[:, cols], nb[:, cols], rmax[:, cols], rmean[:, cols], np.ones((len(S), len(cols)))], -1)
    return Z.reshape(-1, NF + 1)


def fit_theta(Z, y, wt, prior=None, lam=0.0, x0=None):
    l2 = 1e-6

    def f(t):
        z = Z @ t
        L = (wt * (np.logaddexp(0, z) - y * z)).sum()
        g = Z.T @ (wt * (expit(z) - y))
        L += l2 * (t[:NF] ** 2).sum(); g[:NF] += 2 * l2 * t[:NF]
        if prior is not None:
            d = t[:NF] - prior[:NF]
            L += lam * (d ** 2).sum(); g[:NF] += 2 * lam * d
        return L, g
    x0 = np.array([1.0, 0, 0, 0, 0]) if x0 is None else x0
    r = minimize(f, x0, jac=True, method="L-BFGS-B")
    return r.x, r


def apply(theta_cols, S, nb, rmax, rmean):
    """theta_cols: dict col -> theta. Returns new scores (columns without theta keep S)."""
    out = S.copy()
    for j, t in theta_cols.items():
        out[:, j] = t[0] * S[:, j] + t[1] * nb[:, j] + t[2] * rmax[:, j] + t[3] * rmean[:, j] + t[4]
    return out


def main(repo, tdir, fdir, lfdir, out):
    out.mkdir(parents=True, exist_ok=True)
    log = log_(open(out / "run.log", "a"))
    W, Y, vocab = b12.load_windows(repo)
    wid = W["window_id"].to_numpy().astype(str)
    zt, zf, zl = np.load(tdir / "scores.npz"), np.load(fdir / "scores.npz"), np.load(lfdir / "scores.npz")
    assert (zt["window_id"] == wid).all() and (zf["window_id"] == wid).all() and (zl["window_id"] == wid).all()
    P, H = zt["Perch_logits"].astype(np.float64), zt["A"].astype(np.float64)
    F0, LF = zf["Fusion_A"].astype(np.float64), zl["LF1"].astype(np.float64)
    prm = np.load(lfdir / "params.npz"); A1, fcols = prm["LF1"], prm["fcols"]
    sp = {s: (W["split"] == s).to_numpy() for s in b12.SPLITS}
    tr = sp["train"]; tri = np.flatnonzero(tr)
    has_p = ~np.isnan(P).all(0); seen = Y[tr].sum(0) > 0
    taxon = vocab["taxon_class"].to_numpy()
    tax4 = np.where(np.isin(taxon, TAXA4[:3]), taxon, "other")
    source = np.where(has_p & seen, "fused", np.where(has_p, "perch_only", np.where(seen, "head_only", "none")))
    hocols = np.flatnonzero(source == "head_only")
    log(f"columns by source: {dict(zip(*np.unique(source, return_counts=True)))}")

    # ---- sanity: LF-1 = A1 on fused cols; head-only cols carry the head logit; others carry F0
    ev = ~tr
    assert np.allclose(LF[ev][:, fcols], A1[0] * P[ev][:, fcols] + A1[1] * H[ev][:, fcols] + A1[2], rtol=1e-3, atol=1e-3)
    assert np.allclose(LF[:, hocols], H[:, hocols], rtol=5e-3, atol=1e-2), "head-only columns are not raw head logits"
    # ---- honest base scores on train
    Hoof = np.load(lfdir / "H_oof_train.npy").astype(np.float64)
    Str = LF[tri].copy()
    Str[:, fcols] = A1[0] * P[tri][:, fcols] + A1[1] * Hoof[:, fcols] + A1[2]
    Str[:, hocols] = Hoof[:, hocols]
    starts, files = W["start_s"].to_numpy(), W["file"].to_numpy()
    grid = np.abs(starts[tri] / 5.0 - np.round(starts[tri] / 5.0)) < 1e-6
    g_idx = tri[grid]; Sg = Str[grid]
    log(f"train windows {len(tri)}, on the 5 s grid {grid.sum()}; "
        f"train cmAP base (honest) {b12.cmap(Sg, Y[g_idx])[0]:.4f}")
    feats = {"train": (Sg, *context_feats(Sg, files[g_idx], starts[g_idx]))}
    for s in ["val", "test", "test_region"]:
        m = sp[s]
        feats[s] = (LF[m], *context_feats(LF[m], files[m], starts[m]))
    Ytr = Y[g_idx].astype(np.float64)
    npos = Ytr.sum(0); nneg = len(Ytr) - npos
    WT = np.where(Ytr == 1, 0.5 / np.maximum(npos, 1), 0.5 / np.maximum(nneg, 1))

    # ---- T1: group thetas
    groups = {}
    for t in sorted(set(tax4)):
        for src in ["fused", "head_only"]:
            cols = np.flatnonzero((tax4 == t) & (source == src) & (npos > 0))
            if len(cols) == 0:
                continue
            Z = design(*feats["train"], cols)
            th, r = fit_theta(Z, Ytr[:, cols].ravel(), (WT[:, cols] / len(cols)).ravel())
            groups[(t, src)] = th
            log(f"T1 group {t}/{src}: {len(cols)} spp, theta {np.round(th, 3).tolist()}, conv {r.success}")
    t1 = {}
    for j in range(Y.shape[1]):
        key = (tax4[j], "fused" if source[j] == "perch_only" else source[j])
        if source[j] != "none" and key in groups:
            t1[j] = groups[key]

    def vcmap(th):
        return b12.cmap(apply(th, *feats["val"]), Y[sp["val"]])[0]
    cands = {"T1": t1}
    # ---- T2: per-species, shrunk to group
    fitcols = [j for j in t1 if npos[j] > 0]
    for lam in LAMS:
        t2 = dict(t1)
        for j in fitcols:
            Z = design(*feats["train"], [j])
            t2[j], _ = fit_theta(Z, Ytr[:, j], WT[:, j], prior=t1[j], lam=lam, x0=t1[j].copy())
        cands[f"T2_lam{lam}"] = t2
    val = {"LF1": b12.cmap(LF[sp["val"]], Y[sp["val"]])[0]}
    for k, th in cands.items():
        val[k] = vcmap(th); log(f"val cmAP {k}: {val[k]:.4f}")
    pick = max(cands, key=lambda k: val[k])
    log(f"val cmAP LF1 {val['LF1']:.4f} -> PICK {pick} ({val[pick]:.4f})")

    res = {"val_cmAP": val, "pick": pick, "group_theta": {f"{a}/{b}": v.tolist() for (a, b), v in groups.items()},
           "n_train_grid": int(grid.sum())}
    if pick.startswith("T2"):
        th = np.array([cands[pick][j] for j in fitcols])
        res["T2_theta_median_by_taxon"] = {t: np.median(th[tax4[fitcols] == t], 0).tolist()
                                           for t in sorted(set(tax4[fitcols]))}
    rng = np.random.default_rng(SEED)
    nwin = W.groupby("file")["window_id"].transform("size").to_numpy()
    for s in ["val", "test", "test_region"]:
        m = sp[s]; Ys = Y[m]; fl = files[m]
        base = LF[m]
        r = {}
        for k in ["LF1", "T1", pick]:
            S = base if k == "LF1" else apply(cands[k], *feats[s])
            r[k] = {"cmAP": b12.cmap(S, Ys)[0],
                    **{f"cmAP_{t}": b12.cmap(S, Ys, np.flatnonzero(tax4 == t))[0] for t in TAXA4[:3]},
                    "cmAP_rec>=5win": b12.cmap(S[nwin[m] >= 5], Ys[nwin[m] >= 5])[0],
                    "cmAP_rec<5win": b12.cmap(S[nwin[m] < 5], Ys[nwin[m] < 5])[0]}
            if k != "LF1" and s != "val":
                bt = b12.bootstrap(base, S, Ys, fl, rng)
                r[k]["minus_LF1"] = {"diff": r[k]["cmAP"] - r["LF1"]["cmAP"], "ci95": bt["B_minus_A_ci95"],
                                     "P>0": bt["P(B>A)"]}
        res[s] = r
        log(f"{s} " + json.dumps(r, default=float))
    full = LF.copy()
    for s in ["val", "test", "test_region"]:
        full[sp[s]] = apply(cands[pick], *feats[s])
    np.savez_compressed(out / "scores.npz", CTX=full.astype(np.float32), window_id=wid,
                        split=W["split"].to_numpy().astype(str))
    (out / "metrics.json").write_text(json.dumps(res, indent=2, default=float))
    log("DONE")


if __name__ == "__main__":
    main(*(Path(a) for a in sys.argv[1:6]))
