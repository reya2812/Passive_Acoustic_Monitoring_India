"""Doc 17: learned fusion weights (trained on train) instead of val-searched per-taxon weights (doc 10).

Step 1  out-of-fold head-A logits on train: 5 folds grouped by recording (seed 1404), head A refitted on 4 folds
        (same solver, L2 = A's 0.1, same standardisation) and applied to the 5th.
Step 2  learned fusion on train, for 'fused' species (Perch class AND train positives); P = frozen Perch logit,
        H = out-of-fold head logit:
  LF-1  s_j = a_j P_j + c_j H_j + b_j, balanced BCE per species + lam ((a_j-a_t)^2 + (c_j-c_t)^2), a, c >= 0;
        (a_t, c_t) = taxon-shared values fitted first on the pooled taxon data.
  LF-2  s_j(x) = g(x) a_j P_j + (1 - g(x)) c_j H_j + b_j,  g(x) = sigmoid(v . u(x) + d_taxon(j)),
        u = 32 PCA components of the standardised embedding (fitted on train); joint L-BFGS, init from LF-1,
        same shrinkage to LF-1's taxon values, L2 mu on v.
Val picks lam, mu and LF-1 vs LF-2 by val cmAP; no weight is fitted on val. At val/test time H is the doc 08
head (all of train). Perch-only and head-only species keep their single score (as doc 10).
Primary metric: cmAP, paired bootstrap over recordings vs doc 10's fusion F0.

Usage: python b30_learned_fusion.py <repo_preprocessing_dir> <features_dir> <team_baselines_dir> <fusion_dir> <out_dir>
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).parent))
import b12_team_baselines as b12  # noqa: E402
from b04_baseline1 import fit_logreg  # noqa: E402
from b16_fusion import TAXA4  # noqa: E402

SEED, K, NPC = 1404, 5, 32
LAMS, MUS = [0.01, 0.1, 1.0, 10.0], [1.0, 10.0, 100.0]


def log_(f):
    def log(s):
        print(s, flush=True); f.write(s + "\n"); f.flush()
    return log


def bal_weights(Y):
    npos = Y.sum(0); nneg = len(Y) - npos
    return np.where(Y == 1, 0.5 / np.maximum(npos, 1), 0.5 / np.maximum(nneg, 1))


# ------------------------------------------------------------------ LF-1
def fit_pair(P, H, y, wt, prior, lam, x0):
    def f(t):
        a, c, b = t; z = a * P + c * H + b; g = wt * (expit(z) - y)
        L = (wt * (np.logaddexp(0, z) - y * z)).sum()
        pen = lam * ((a - prior[0]) ** 2 + (c - prior[1]) ** 2) if prior is not None else 0.0
        ga = (g * P).sum() + (2 * lam * (a - prior[0]) if prior is not None else 0)
        gc = (g * H).sum() + (2 * lam * (c - prior[1]) if prior is not None else 0)
        return L + pen, np.array([ga, gc, g.sum()])
    r = minimize(f, x0, jac=True, method="L-BFGS-B", bounds=[(0, None), (0, None), (None, None)])
    return r.x


def fit_lf1(P, H, Y, tax, lam):
    """P, H, Y: [n, Kf] train (out-of-fold H). Returns a, c, b [Kf] and taxon priors."""
    wt = bal_weights(Y)
    pri = {}
    for t in np.unique(tax):
        m = tax == t
        # pooled taxon fit: each species' balanced weights sum to 1, so divide by the number of species
        pri[t] = fit_pair(P[:, m].ravel(), H[:, m].ravel(), Y[:, m].ravel(), wt[:, m].ravel() / m.sum(),
                          None, 0.0, np.array([0.5, 0.5, 0.0]))
    A = np.zeros((3, P.shape[1]))
    for j in range(P.shape[1]):
        p = pri[tax[j]]
        A[:, j] = fit_pair(P[:, j], H[:, j], Y[:, j], wt[:, j], p[:2], lam, p.copy())
    return A, pri


# ------------------------------------------------------------------ LF-2
def fit_lf2(P, H, Y, U, tidx, nt, A1, pri_ac, lam, mu):
    n, Kf = P.shape; d = U.shape[1]
    wt = bal_weights(Y) / Kf
    pa, pc = pri_ac[:, 0], pri_ac[:, 1]

    def unpack(t):
        return t[:d], t[d:d + nt], t[d + nt:d + nt + Kf], t[d + nt + Kf:d + nt + 2 * Kf], t[d + nt + 2 * Kf:]

    def f(t):
        v, dt, a, c, b = unpack(t)
        g = expit((U @ v)[:, None] + dt[tidx][None, :])
        AP, CH = a * P, c * H
        z = g * AP + (1 - g) * CH + b
        G = wt * (expit(z) - Y)
        L = (wt * (np.logaddexp(0, z) - Y * z)).sum() + lam * (((a - pa) ** 2).sum() + ((c - pc) ** 2).sum()) / Kf \
            + 0.5 * mu * (v ** 2).sum() / n
        Ge = G * (AP - CH) * g * (1 - g)
        gv = U.T @ Ge.sum(1) + mu * v / n
        gd = np.bincount(tidx, Ge.sum(0), minlength=nt)
        ga = (G * g * P).sum(0) + 2 * lam * (a - pa) / Kf
        gc = (G * (1 - g) * H).sum(0) + 2 * lam * (c - pc) / Kf
        gb = G.sum(0)
        return L, np.concatenate([gv, gd, ga, gc, gb])

    # init: gate at 0.5 everywhere -> scale a, c by 2 to reproduce LF-1
    t0 = np.concatenate([np.zeros(d), np.zeros(nt), 2 * A1[0], 2 * A1[1], A1[2]])
    bounds = [(None, None)] * (d + nt) + [(0, None)] * (2 * Kf) + [(None, None)] * Kf
    r = minimize(f, t0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 300})
    return unpack(r.x), r


def lf2_scores(P, H, U, tidx, prm):
    v, dt, a, c, b = prm
    g = expit((U @ v)[:, None] + dt[tidx][None, :])
    return g * a * P + (1 - g) * c * H + b, g


# ------------------------------------------------------------------ main
def main(repo, feat, tdir, fdir, out):
    out.mkdir(parents=True, exist_ok=True)
    log = log_(open(out / "run.log", "a"))
    W, Y, vocab = b12.load_windows(repo)
    wid = W["window_id"].to_numpy().astype(str)
    zt, zf = np.load(tdir / "scores.npz"), np.load(fdir / "scores.npz")
    assert (zt["window_id"] == wid).all() and (zf["window_id"] == wid).all()
    Pall, Hall, F0 = zt["Perch_logits"].astype(np.float64), zt["A"].astype(np.float64), zf["Fusion_A"].astype(np.float64)
    sp = {s: (W["split"] == s).to_numpy() for s in b12.SPLITS}
    tr = sp["train"]
    has_p = ~np.isnan(Pall).all(0)
    seen = Y[tr].sum(0) > 0
    fcols = np.flatnonzero(has_p & seen)
    taxon = vocab["taxon_class"].to_numpy()
    tax4 = np.where(np.isin(taxon, TAXA4[:3]), taxon, "other")
    tnames = sorted(set(tax4[fcols])); tidx = np.array([tnames.index(t) for t in tax4[fcols]])
    log(f"fused species {len(fcols)}; taxa {dict(zip(*np.unique(tax4[fcols], return_counts=True)))}")
    # sanity: F0 = w P + (1-w) H on fused columns (doc 10 raw fusion)
    fm = json.loads((fdir / "metrics.json").read_text())["val_search"]["A_raw_taxon"]["per_taxon"]
    w0 = np.array([fm[t]["w"] for t in tax4[fcols]])
    assert np.allclose(F0[:, fcols], w0 * Pall[:, fcols] + (1 - w0) * Hall[:, fcols], rtol=5e-3, atol=1e-2)  # saved scores are float16

    # ---- step 1: out-of-fold head A on train
    hp = np.load(tdir / "heads.npz")
    oof_path = out / "H_oof_train.npy"
    tri = np.flatnonzero(tr)
    if oof_path.exists():
        Hoof = np.load(oof_path)
    else:
        emb, _, _ = b12.load_A(feat, W, [0])
        X = ((emb[tri] - hp["mu"]) / hp["sd"]).astype(np.float32); del emb
        files = W["file"].to_numpy()[tri]
        uf = np.unique(files); rng = np.random.default_rng(SEED); rng.shuffle(uf)
        fid = {f: i % K for i, f in enumerate(uf)}
        fold = np.array([fid[f] for f in files])
        Hoof = np.zeros((len(tri), Y.shape[1]), np.float32)
        init = np.concatenate([hp["WA"].ravel(), hp["bA"]]).astype(np.float64)
        for k in range(K):
            t0 = time.time(); a, b = fold != k, fold == k
            Wk, bk, r = fit_logreg(X[a], Y[tri][a], float(hp["l2A"]), init=init)
            Hoof[b] = X[b] @ Wk + bk
            log(f"fold {k}: train {a.sum()} heldout {b.sum()} iters {r.nit} conv {r.success} {(time.time() - t0) / 60:.1f} min")
        np.save(oof_path, Hoof); del X
    Ytr = Y[tri][:, fcols].astype(np.float64)
    Ptr, Htr = Pall[tri][:, fcols], Hoof[:, fcols].astype(np.float64)
    log(f"head in-sample vs out-of-fold train cmAP: {b12.cmap(Hall[tri], Y[tri])[0]:.3f} vs {b12.cmap(Hoof, Y[tri])[0]:.3f}")

    def full_scores(m, Sf):
        S = F0[m].copy(); S[:, fcols] = Sf; return S

    def vcmap(Sf):
        return b12.cmap(full_scores(sp["val"], Sf), Y[sp["val"]])[0]

    res = {"fused_species": int(len(fcols)), "doc10_w": {t: fm[t]["w"] for t in tnames}}
    # ---- LF-1
    lf1 = {}
    for lam in LAMS:
        A1, pri = fit_lf1(Ptr, Htr, Ytr, tax4[fcols], lam)
        Sv = A1[0] * Pall[sp["val"]][:, fcols] + A1[1] * Hall[sp["val"]][:, fcols] + A1[2]
        lf1[lam] = (A1, pri, vcmap(Sv))
        log(f"LF-1 lam {lam}: val cmAP {lf1[lam][2]:.4f}; taxon priors " +
            str({t: [round(x, 3) for x in p] for t, p in pri.items()}))
    lam = max(LAMS, key=lambda l: lf1[l][2]); A1, pri, v1 = lf1[lam]
    res["LF1"] = {"val_by_lam": {str(l): lf1[l][2] for l in LAMS}, "lam": lam, "val_cmAP": v1,
                  "taxon_prior_a_c_b": {t: p.tolist() for t, p in pri.items()}}
    # ---- LF-2 (gate on 32 PCs of the standardised train embedding)
    emb, _, _ = b12.load_A(feat, W, [0])
    X = ((emb - hp["mu"]) / hp["sd"]).astype(np.float32); del emb
    Xc = X[tri] - X[tri].mean(0)
    _, _, Vt = np.linalg.svd(Xc[np.random.default_rng(SEED).choice(len(tri), min(20000, len(tri)), replace=False)],
                             full_matrices=False)
    comp = Vt[:NPC]; mean = X[tri].mean(0)
    U = ((X - mean) @ comp.T).astype(np.float64); U /= U[tri].std(0); del X, Xc
    pri_ac = np.array([pri[t][:2] for t in tax4[fcols]])
    lf2 = {}
    for mu in MUS:
        t0 = time.time()
        prm, r = fit_lf2(Ptr, Htr, Ytr, U[tri], tidx, len(tnames), A1, pri_ac, lam, mu)
        Sv, gv = lf2_scores(Pall[sp["val"]][:, fcols], Hall[sp["val"]][:, fcols], U[sp["val"]], tidx, prm)
        lf2[mu] = (prm, vcmap(Sv))
        log(f"LF-2 mu {mu}: val cmAP {lf2[mu][1]:.4f}; iters {r.nit} conv {r.success}; gate mean/sd on val "
            f"{gv.mean():.3f}/{gv.std():.3f}; {(time.time() - t0) / 60:.1f} min")
    mu = max(MUS, key=lambda m: lf2[m][1]); prm2, v2 = lf2[mu]
    res["LF2"] = {"val_by_mu": {str(m): lf2[m][1] for m in MUS}, "mu": mu, "val_cmAP": v2,
                  "gate_bias_by_taxon": dict(zip(tnames, prm2[1].tolist()))}
    pick = "LF1" if v1 >= v2 else "LF2"
    res["pick"] = pick
    log(f"val cmAP: F0 {vcmap(F0[sp['val']][:, fcols]):.4f}  LF1 {v1:.4f}  LF2 {v2:.4f}  -> PICK {pick}")

    def scores(m, which):
        if which == "F0":
            return F0[m]
        if which == "LF1":
            return full_scores(m, A1[0] * Pall[m][:, fcols] + A1[1] * Hall[m][:, fcols] + A1[2])
        return full_scores(m, lf2_scores(Pall[m][:, fcols], Hall[m][:, fcols], U[m], tidx, prm2)[0])

    # learned Perch share a/(a+c) by taxon (LF-1), vs doc 10's w
    share = A1[0] / np.maximum(A1[0] + A1[1], 1e-9)
    # P and H have different scales: express as the share of score variance on train
    sdP, sdH = Ptr.std(0), Htr.std(0)
    vshare = (A1[0] * sdP) / np.maximum(A1[0] * sdP + A1[1] * sdH, 1e-9)
    res["LF1_share_by_taxon"] = {t: {"median_a_over_a_plus_c": float(np.median(share[tax4[fcols] == t])),
                                     "median_perch_share_of_spread": float(np.median(vshare[tax4[fcols] == t])),
                                     "n": int((tax4[fcols] == t).sum())} for t in tnames}
    res["doc10_share_of_spread"] = {t: float(np.median((w0 * sdP / (w0 * sdP + (1 - w0) * sdH))[tax4[fcols] == t]))
                                    for t in tnames}
    rng = np.random.default_rng(SEED)
    for s in ["val", "test", "test_region"]:
        m = sp[s]; Ys = Y[m]; files = W["file"].to_numpy()[m]
        r = {}
        for v in ["F0", "LF1", "LF2"]:
            S = scores(m, v)
            r[v] = {"cmAP": b12.cmap(S, Ys)[0], "cmAP_perch341": b12.cmap(S, Ys, np.flatnonzero(has_p))[0],
                    "cmAP_fused": b12.cmap(S, Ys, fcols)[0],
                    **{f"cmAP_{t}": b12.cmap(S, Ys, np.flatnonzero(tax4 == t))[0] for t in TAXA4[:3]}}
        if s != "val":
            for v in ["LF1", "LF2"]:
                bt = b12.bootstrap(scores(m, "F0"), scores(m, v), Ys, files, rng)
                r[v]["minus_F0"] = {"diff": r[v]["cmAP"] - r["F0"]["cmAP"], "ci95": bt["B_minus_A_ci95"],
                                    "P>0": bt["P(B>A)"]}
        res[s] = r
        log(f"{s} " + json.dumps(r, default=float))
    np.savez_compressed(out / "scores.npz", LF1=scores(np.ones(len(W), bool), "LF1").astype(np.float32),
                        LF2=scores(np.ones(len(W), bool), "LF2").astype(np.float32), window_id=wid,
                        split=W["split"].to_numpy().astype(str))
    np.savez(out / "params.npz", LF1=A1, fcols=fcols, LF2_v=prm2[0], LF2_d=prm2[1], LF2_a=prm2[2], LF2_c=prm2[3],
             LF2_b=prm2[4], pca_comp=comp, pca_mean=mean)
    (out / "metrics.json").write_text(json.dumps(res, indent=2, default=float))
    log("DONE")


if __name__ == "__main__":
    main(*(Path(a) for a in sys.argv[1:6]))
