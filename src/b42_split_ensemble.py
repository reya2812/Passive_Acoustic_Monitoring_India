"""Doc 27: Track A (max over full + pieces, no fitting) and Track B (learned split-ensemble SE) vs LF-1.

SE for fused species j:  s = a P_full + c H + sum_f (d_f Pmax_f + e_f Pmean_f) + b,  all weights >= 0,
balanced BCE on the train subset (H = out-of-fold head logits), shrunk to taxon-pooled weights by lam.
Perch-only species use their taxon's pooled weights (no H term); head-only species keep H.
Val picks the candidate (kind x lam) by val cmAP. Measures: cmAP (bootstrap over recordings vs LF-1) and
co-occurring species recall (CSR) on windows with >= 2 labelled informative species, test + test_region pooled,
using per-species percentile-of-val scores.

Usage: python b42_split_ensemble.py <repo> <team_baselines_dir> <learned_fusion_dir> <split_scores_dir> <out_dir>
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
from b41_split_scores import window_subset  # noqa: E402

LAMS = [0.01, 0.1, 1.0, 10.0]
SEED, NB = 1404, 500


def load_kind(d, kind, wid):
    pos = {w: i for i, w in enumerate(wid)}
    fs = sorted(d.glob(f"{kind}_shard*_part*.npz"))
    if not fs:
        return None
    K = None
    for f in fs:
        z = np.load(f)
        if K is None:
            K = z["Pmax"].shape[1]
            Pmax = np.full((len(wid), K), np.nan, np.float32); Pmean = Pmax.copy()
        r = np.array([pos[i] for i in z["ids"]])
        Pmax[r] = z["Pmax"]; Pmean[r] = z["Pmean"]
    return Pmax, Pmean


def bal_w(Y):
    npos = Y.sum(0); nneg = len(Y) - npos
    return np.where(Y == 1, 0.5 / np.maximum(npos, 1), 0.5 / np.maximum(nneg, 1))


def fit_w(Z, y, wt, prior=None, lam=0.0, x0=None):
    """Z: [n, F] features (last column = 1 for bias). Non-negative weights except bias."""
    F = Z.shape[1]

    def f(t):
        z = Z @ t; g = wt * (expit(z) - y)
        L = (wt * (np.logaddexp(0, z) - y * z)).sum(); G = Z.T @ g
        if prior is not None:
            d = t[:-1] - prior[:-1]; L += lam * (d ** 2).sum(); G[:-1] += 2 * lam * d
        return L, G
    x0 = np.r_[np.full(F - 1, 0.3), 0.0] if x0 is None else x0
    r = minimize(f, x0, jac=True, method="L-BFGS-B", bounds=[(0, None)] * (F - 1) + [(None, None)])
    return r.x


def feats(cols_feats, rows):
    """cols_feats: list of [n_all, K] arrays; returns [len(rows), K, F+1]."""
    X = np.stack([a[rows] for a in cols_feats], -1)
    return np.concatenate([X, np.ones(X.shape[:2] + (1,))], -1)


def csr(S, Y, inf, rowsel, pct_ref):
    """Per-window co-occurring species recall for rows in rowsel; scores turned into per-species percentiles."""
    ii = np.flatnonzero(inf); out = []
    srt = [np.sort(pct_ref[:, j]) for j in ii]
    for r in rowsel:
        lab = np.flatnonzero(Y[r, ii])
        if len(lab) < 2:
            out.append(np.nan); continue
        p = np.array([np.searchsorted(srt[k], S[r, j], side="right") / len(srt[k]) for k, j in enumerate(ii)])
        top = np.argsort(-p, kind="stable")[:len(lab)]
        out.append(len(set(top) & set(lab)) / len(lab))
    return np.array(out)


def boot_mean_diff(a, b, groups, rng):
    m = ~np.isnan(a) & ~np.isnan(b); a, b, groups = a[m], b[m], groups[m]
    ug, inv = np.unique(groups, return_inverse=True); o = []
    for _ in range(NB):
        w = np.bincount(rng.integers(len(ug), size=len(ug)), minlength=len(ug))[inv].astype(float)
        o.append((w * (a - b)).sum() / w.sum())
    o = np.array(o)
    return {"n": int(m.sum()), "recs": int(len(ug)), "base": float(b.mean()), "new": float(a.mean()),
            "diff": float(a.mean() - b.mean()), "ci95": [float(np.percentile(o, 2.5)), float(np.percentile(o, 97.5))],
            "P>0": float((o > 0).mean())}


def main(repo, tdir, lfdir, sdir, out):
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "run.log", "a")
    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()
    W, Y, vocab = b12.load_windows(repo)
    wid = W["window_id"].to_numpy().astype(str)
    zt, zl = np.load(tdir / "scores.npz"), np.load(lfdir / "scores.npz")
    assert (zt["window_id"] == wid).all() and (zl["window_id"] == wid).all()
    P, H, LF = (zt["Perch_logits"].astype(np.float64), zt["A"].astype(np.float64), zl["LF1"].astype(np.float64))
    prm = np.load(lfdir / "params.npz"); A1, fcols = prm["LF1"], prm["fcols"]
    sp = {s: (W.split == s).to_numpy() for s in b12.SPLITS}
    sub = np.zeros(len(W), bool); sub[window_subset(W).index] = True
    tr_rows = np.flatnonzero(sp["train"] & sub)
    tri = np.flatnonzero(sp["train"])
    Hoof_all = np.full_like(H, np.nan); Hoof_all[tri] = np.load(lfdir / "H_oof_train.npy")
    Htr = H.copy(); Htr[tri] = Hoof_all[tri]                      # honest H on train, full head elsewhere
    has_p = ~np.isnan(P).all(0); seen = Y[sp["train"]].sum(0) > 0; inf = has_p | seen
    taxon = vocab["taxon_class"].to_numpy(); tax4 = np.where(np.isin(taxon, TAXA4[:3]), taxon, "other")
    pocols = np.flatnonzero(has_p & ~seen)
    kinds = {k: v for k in ["FB", "TP", "MX"] if (v := load_kind(sdir, k, wid)) is not None}
    log(f"kinds available: {list(kinds)}; train subset rows {len(tr_rows)}")
    ev = sp["val"] | sp["test"] | sp["test_region"]
    for k, (mx, mn) in kinds.items():
        cov = (~np.isnan(mx[:, fcols[0]]))
        log(f"{k}: coverage test {cov[sp['test']].mean():.3f} region {cov[sp['test_region']].mean():.3f} "
            f"val {cov[sp['val']].mean():.3f} train-subset {cov[tr_rows].mean():.3f}")
    files = W["file"].to_numpy(); rng = np.random.default_rng(SEED)
    res = {"kinds": list(kinds)}

    def evaluate(name, S):
        r = {}
        for s in ["val", "test", "test_region"]:
            m = sp[s]
            r[s] = {"cmAP": b12.cmap(S[m], Y[m])[0],
                    **{f"cmAP_{t}": b12.cmap(S[m], Y[m], np.flatnonzero(tax4 == t))[0] for t in TAXA4[:3]}}
            if s != "val":
                bt = b12.bootstrap(LF[m], S[m], Y[m], files[m], rng)
                r[s]["minus_LF1"] = {"diff": r[s]["cmAP"] - b12.cmap(LF[m], Y[m])[0], "ci95": bt["B_minus_A_ci95"],
                                     "P>0": bt["P(B>A)"]}
        return r

    eval_rows = np.flatnonzero(sp["test"] | sp["test_region"])
    multi = eval_rows[(Y[eval_rows][:, inf].sum(1) >= 2)]
    csr_base = csr(LF, Y, inf, multi, LF[sp["val"]])

    def csr_cmp(S):
        c = csr(S, Y, inf, multi, S[sp["val"]])
        out_ = {"all": boot_mean_diff(c, csr_base, files[multi], rng)}
        ot = W["overlap_type"].to_numpy()[multi]
        for t in ["none", "time_only", "time_freq"]:
            m = ot == t
            if m.sum() > 5:
                out_[t] = boot_mean_diff(c[m], csr_base[m], files[multi][m], rng)
        return out_

    # ---------------- Track A
    res["trackA"] = {}
    for k, (mx, mn) in kinds.items():
        Ps = np.where(np.isnan(mx), P, np.fmax(P, mx))
        S = LF.copy()
        S[:, fcols] = A1[0] * Ps[:, fcols] + A1[1] * H[:, fcols] + A1[2]
        S[:, pocols] = Ps[:, pocols]
        S[~ev] = LF[~ev]
        e = evaluate(f"A-{k}", S); e["CSR"] = csr_cmp(S)
        t, rr = e["test"]["minus_LF1"], e["CSR"]["all"]
        e["PASS"] = bool(t["diff"] >= -0.01 and rr["diff"] >= 0.02 and rr["ci95"][0] > 0)
        res["trackA"][k] = e
        log(f"Track A {k}: test cmAP {e['test']['cmAP']:.4f} ({t['diff']:+.4f} {np.round(t['ci95'], 3).tolist()}), "
            f"region {e['test_region']['minus_LF1']['diff']:+.4f}, CSR {rr['diff']:+.3f} {np.round(rr['ci95'], 3).tolist()} "
            f"-> {'PASS' if e['PASS'] else 'FAIL'}")

    # ---------------- Track B
    cands = {}
    combos = {k: [k] for k in kinds if not (k == "MX" and np.isnan(kinds["MX"][0][tr_rows, fcols[0]]).mean() > 0.5)}
    if len([k for k in combos if k in ("FB", "TP")]) == 2:
        combos["ALL"] = [k for k in combos]
    combos["NONE"] = []                                               # control: refit without split features
    Ytr = Y[tr_rows][:, fcols].astype(np.float64); WT = bal_w(Ytr)
    tf = tax4[fcols]
    for cname, ks in combos.items():
        F_list = [P, Htr] + [a for k in ks for a in kinds[k]]
        F_list = [np.nan_to_num(a, nan=0.0) for a in F_list]
        Ztr = feats([a[:, fcols] for a in F_list], tr_rows)          # [n, Kf, F+1]
        pri = {}
        for t in np.unique(tf):
            m = tf == t
            pri[t] = fit_w(Ztr[:, m].reshape(-1, Ztr.shape[2]), Ytr[:, m].ravel(), (WT[:, m] / m.sum()).ravel())
        for lam in LAMS:
            Wt = np.zeros((len(fcols), Ztr.shape[2]))
            for jj in range(len(fcols)):
                p_ = pri[tf[jj]]
                Wt[jj] = fit_w(Ztr[:, jj], Ytr[:, jj], WT[:, jj], prior=p_, lam=lam, x0=p_.copy())
            S = LF.copy()
            rows = np.flatnonzero(ev)
            Zev = feats([a[:, fcols] for a in F_list], rows)
            S[rows[:, None], fcols[None, :]] = (Zev * Wt[None]).sum(-1)
            for j in pocols:                                           # Perch-only: taxon weights, no H
                p_ = pri.get(tax4[j])
                if p_ is None:
                    continue
                Zj = np.stack([F_list[0][rows, j], np.zeros(len(rows))] + [a[rows, j] for a in F_list[2:]] +
                              [np.ones(len(rows))], -1)
                S[rows, j] = Zj @ p_
            v = b12.cmap(S[sp["val"]], Y[sp["val"]])[0]
            cands[(cname, lam)] = (v, S, Wt, pri)
            log(f"SE-{cname} lam {lam}: val cmAP {v:.4f}")
    v_lf = b12.cmap(LF[sp["val"]], Y[sp["val"]])[0]
    pick = max([k for k in cands if k[0] != "NONE"], key=lambda k: cands[k][0])
    lnone = max(LAMS, key=lambda l: cands[("NONE", l)][0]); S_none = cands[("NONE", lnone)][1]
    log(f"control SE-NONE best lam {lnone}: val {cands[('NONE', lnone)][0]:.4f}")
    log(f"val cmAP LF-1 {v_lf:.4f} -> PICK SE-{pick[0]} lam {pick[1]} ({cands[pick][0]:.4f})")
    res["trackB_val"] = {f"SE-{c}_lam{l}": v[0] for (c, l), v in cands.items()}
    res["trackB_val"]["LF1"] = v_lf
    res["trackB_pick"] = {"cand": pick[0], "lam": pick[1]}
    v, S, Wt, pri = cands[pick]
    e = evaluate("pick", S); e["CSR"] = csr_cmp(S)
    t, g, rr = e["test"]["minus_LF1"], e["test_region"]["minus_LF1"], e["CSR"]["all"]
    e["ADOPT"] = bool(t["diff"] >= 0.01 and t["ci95"][0] > 0 and g["diff"] >= -0.01 and g["ci95"][0] >= -0.02)
    e["helps_overlap"] = bool(rr["diff"] >= 0.02 and rr["ci95"][0] > 0)

    def vs_none(Sx):
        o = {}
        for s_ in ["test", "test_region"]:
            m = sp[s_]; bt = b12.bootstrap(S_none[m], Sx[m], Y[m], files[m], rng)
            o[s_] = {"diff": b12.cmap(Sx[m], Y[m])[0] - b12.cmap(S_none[m], Y[m])[0], "ci95": bt["B_minus_A_ci95"],
                     "P>0": bt["P(B>A)"]}
        c_x = csr(Sx, Y, inf, multi, Sx[sp["val"]]); c_n = csr(S_none, Y, inf, multi, S_none[sp["val"]])
        o["CSR"] = boot_mean_diff(c_x, c_n, files[multi], rng)
        o["splitting_helps"] = bool(o["test"]["diff"] >= 0.01 and o["test"]["ci95"][0] > 0 and
                                    o["CSR"]["diff"] >= 0.02 and o["CSR"]["ci95"][0] > 0)
        return o
    e["vs_SE_NONE"] = vs_none(S)
    e_none = evaluate("NONE", S_none); e_none["CSR"] = csr_cmp(S_none); res["SE_NONE"] = e_none
    nf = Wt.shape[1] - 1
    names = ["P_full", "H"] + [f"{k}_{s}" for k in combos[pick[0]] for s in ("max", "mean")]
    e["weights_median_by_taxon"] = {t: dict(zip(names, np.median(Wt[tf == t, :nf], 0).round(3).tolist()))
                                    for t in np.unique(tf)}
    # all other candidates' best lam on test, reported
    rep = {}
    for c in combos:
        lb = max(LAMS, key=lambda l: cands[(c, l)][0])
        if (c, lb) == pick:
            continue
        ee = evaluate(c, cands[(c, lb)][1]); ee["CSR"] = csr_cmp(cands[(c, lb)][1])
        if c != "NONE":
            ee["vs_SE_NONE"] = vs_none(cands[(c, lb)][1])
        rep[f"SE-{c}_lam{lb}"] = ee
    res["trackB"] = e; res["trackB_others"] = rep
    log(f"Track B pick: test {t['diff']:+.4f} {np.round(t['ci95'], 3).tolist()}, region {g['diff']:+.4f} "
        f"{np.round(g['ci95'], 3).tolist()}, CSR {rr['diff']:+.3f} {np.round(rr['ci95'], 3).tolist()} -> "
        f"{'ADOPT' if e['ADOPT'] else 'STOP'}; helps overlap: {e['helps_overlap']}")
    vn = e["vs_SE_NONE"]
    log(f"  pick vs SE-NONE: test {vn['test']['diff']:+.4f} {np.round(vn['test']['ci95'], 3).tolist()}, "
        f"CSR {vn['CSR']['diff']:+.3f} {np.round(vn['CSR']['ci95'], 3).tolist()} -> splitting helps: {vn['splitting_helps']}")
    for kname, ee in rep.items():
        log(f"  reported {kname}: test {ee['test']['minus_LF1']['diff']:+.4f}, region "
            f"{ee['test_region']['minus_LF1']['diff']:+.4f}, CSR {ee['CSR']['all']['diff']:+.3f}")
    np.savez_compressed(out / "pick_scores.npz", SE=S.astype(np.float32), window_id=wid)
    (out / "metrics.json").write_text(json.dumps(res, indent=2, default=float))
    log("DONE")


if __name__ == "__main__":
    main(*(Path(a) for a in sys.argv[1:6]))
