"""Pilot 1 (doc 12): contributor-aware positive-unlabelled (PU) loss vs the naive loss, linear head on the
cached Perch embeddings (same features, standardisation and L2 = 0.1 as Baseline A).

Per class j and training window i:
  P  : j boxed in the window                                   (positive)
  N  : j not boxed, but j is in the recording's target set     (known negative: the volunteer was listening for j)
  U  : j not boxed, and j is not a target of that recording    (unlabelled)
Target set of a recording = species boxed anywhere in it (boxes_a.csv, species rank).

Losses (positives always carry half the weight, as in Baseline A's balanced weighting):
  naive : 0.5 E_P[l+] + 0.5 E_{N u U}[l-]                                  (= Baseline A)
  mask  : 0.5 E_P[l+] + 0.5 E_N[l-]                                         (U ignored)
  PU    : 0.5 E_P[l+] + 0.5 ( a_j E_N[l-] + (1 - a_j) smax( E_U[l-] - pi_j E_P[l-] ) )
          a_j = |N| / (|N| + |U|); smax = smooth max(0, .) (non-negative PU risk, Kiryo et al. 2017);
          pi_j = c * q_j, q_j = rate of j in the windows of recordings that target j; c chosen on val.
Checks:
  (a) simulation: in each training recording with >= 2 target species, hide one random species (seed 1404):
      its boxes and its target-set entry are removed. Evaluate on the real test labels.
  (b) real: test cmAP counted only on each recording's target species.

Usage: python b20_pu_pilot.py <repo_preprocessing_dir> <features_dir> <name_map.csv> <out_dir>
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).parent))
import b12_team_baselines as b12  # noqa: E402

L2 = 0.1
C_GRID = [0.03, 0.1, 0.3]
TAU = 1e-3
N_BOOT = 500


def fit(X, Y, T, mode, pi=None, l2=L2, maxiter=500):
    """X [n,d] float32; Y [n,k] {0,1}; T [n,k] bool target-of-recording. Returns W, b, result."""
    n, d = X.shape; k = Y.shape[1]
    P = (Y == 1).astype(np.float32)
    if mode == "naive":
        N = 1 - P; U = np.zeros_like(P)
    elif mode == "mask":
        N = ((Y == 0) & T).astype(np.float32); U = np.zeros_like(P)
    else:
        N = ((Y == 0) & T).astype(np.float32); U = ((Y == 0) & ~T).astype(np.float32)
    nP, nN, nU = P.sum(0), N.sum(0), U.sum(0)
    act = nP > 0
    a = np.where(nN + nU > 0, nN / np.maximum(nN + nU, 1), 0).astype(np.float32)
    if mode != "pu":
        a = np.ones(k, np.float32)
    pi = np.zeros(k, np.float32) if pi is None else pi.astype(np.float32)
    iP, iN, iU = 1 / np.maximum(nP, 1), 1 / np.maximum(nN, 1), 1 / np.maximum(nU, 1)
    hasN, hasU = (nN > 0).astype(np.float32), (nU > 0).astype(np.float32)
    act_f = act.astype(np.float32)

    def f(theta):
        W = theta[: d * k].reshape(d, k).astype(np.float32); b = theta[d * k:].astype(np.float32)
        Z = X @ W + b
        lp, ln = np.logaddexp(0, -Z), np.logaddexp(0, Z)
        sg = expit(Z)
        EPp = (P * lp).sum(0) * iP; EPn = (P * ln).sum(0) * iP
        EN = (N * ln).sum(0) * iN * hasN; EU = (U * ln).sum(0) * iU * hasU
        r = EU - pi * EPn
        s = TAU * np.logaddexp(0, r / TAU); ds = expit(r / TAU)
        L = act_f * (0.5 * EPp + 0.5 * (a * EN + (1 - a) * s * hasU))
        # dL/dZ
        G = act_f * (-0.5 * (1 - sg) * P * iP
                     + 0.5 * a * sg * N * iN * hasN
                     + 0.5 * (1 - a) * hasU * ds * (sg * U * iU - pi * sg * P * iP))
        loss = float(L.sum(dtype=np.float64) + 0.5 * l2 * (W.astype(np.float64) ** 2).sum())
        gW = X.T @ G + l2 * W; gb = G.sum(0)
        return loss, np.concatenate([gW.ravel(), gb]).astype(np.float64)

    r = minimize(f, np.zeros(d * k + k), jac=True, method="L-BFGS-B", options={"maxiter": maxiter})
    return r.x[: d * k].reshape(d, k).astype(np.float32), r.x[d * k:].astype(np.float32), r


def cmap_masked(S, Y, M, w=None):
    """Mean AP over classes, each class using only rows where M[:, j]; classes need >= 1 positive there."""
    v = []
    for j in range(Y.shape[1]):
        m = M[:, j]
        if w is not None:
            m = m & (w > 0)
        y = Y[m, j]
        if 0 < y.sum() < len(y):
            v.append(average_precision_score(y, S[m, j], sample_weight=None if w is None else w[m]))
    return float(np.mean(v)) if v else np.nan, len(v)


def boot(Sa, Sb, Y, M, files, rng, cols=None):
    cols = np.arange(Y.shape[1]) if cols is None else cols
    Y, M, Sa, Sb = Y[:, cols], M[:, cols], Sa[:, cols], Sb[:, cols]
    uf, inv = np.unique(files, return_inverse=True); out = []
    for _ in range(N_BOOT):
        w = np.bincount(rng.integers(len(uf), size=len(uf)), minlength=len(uf))[inv].astype(float)
        out.append(cmap_masked(Sb, Y, M, w)[0] - cmap_masked(Sa, Y, M, w)[0])
    o = np.array(out)
    return {"diff": float(cmap_masked(Sb, Y, M)[0] - cmap_masked(Sa, Y, M)[0]),
            "ci95": [float(np.nanpercentile(o, 2.5)), float(np.nanpercentile(o, 97.5))], "P>0": float(np.mean(o > 0))}


def main(repo, feat, map_csv, out):
    out.mkdir(parents=True, exist_ok=True)
    W, Y, vocab = b12.load_windows(repo)
    nm = pd.read_csv(map_csv, dtype={"perch_idx": str})
    pidx = dict(zip(nm["class_key"], nm["perch_idx"].fillna("")))
    perch_cols = sorted({int(i) for s in [pidx.get(k, "") for k in vocab["species_key"]] if s for i in s.split("|")})
    emb, _, _ = b12.load_A(feat, W, perch_cols)
    sp = {s: (W["split"] == s).to_numpy() for s in b12.SPLITS}
    tr, va = sp["train"], sp["val"]
    mu, sd = emb[tr].mean(0), emb[tr].std(0) + 1e-6
    X = ((emb - mu) / sd).astype(np.float32); del emb
    files = W["file"].to_numpy()

    # target sets from the box table
    bx = pd.read_csv(repo / "data/processed/boxes_a.csv", low_memory=False, usecols=["file", "species_key", "is_species"])
    ci = dict(zip(vocab["species_key"].astype(int), vocab["class_idx"]))
    bx = bx[bx["is_species"].astype(bool) & bx["species_key"].notna()]
    bx["j"] = bx["species_key"].astype(int).map(ci)
    tgt = bx.dropna(subset=["j"]).groupby("file")["j"].apply(lambda s: sorted(set(int(x) for x in s))).to_dict()
    uf = np.unique(files); fpos = {f: i for i, f in enumerate(uf)}
    TF = np.zeros((len(uf), len(vocab)), bool)
    for f, js in tgt.items():
        if f in fpos:
            TF[fpos[f], js] = True
    fi = np.array([fpos[f] for f in files])
    T = TF[fi]
    # every labelled positive must be a target of its recording
    assert not ((Y == 1) & ~T).any(), "a boxed species is missing from its recording's target set"
    q = np.array([Y[tr & T[:, j], j].mean() if (tr & T[:, j]).any() else 0 for j in range(len(vocab))], np.float32)
    seen = Y[tr].sum(0) > 0
    res = {"setup": {"l2": L2, "c_grid": C_GRID, "tau": TAU,
                     "train_frac_pairs_U": float(((Y[tr] == 0) & ~T[tr]).mean()),
                     "train_frac_pairs_N": float(((Y[tr] == 0) & T[tr]).mean()),
                     "median_q": float(np.median(q[seen]))}}
    print(res["setup"], flush=True)

    def evaluate(S, tag):
        r = {}
        for s in ["val", "test", "test_region"]:
            m = sp[s]
            r[s] = {"cmAP": b12.cmap(S[m], Y[m])[0], "target_cmAP": cmap_masked(S[m], Y[m], T[m])[0],
                    "n_target_classes": cmap_masked(S[m], Y[m], T[m])[1]}
        print(tag, {s: {k: round(v, 4) for k, v in r[s].items()} for s in r}, flush=True)
        return r

    def run(Ytr, Ttr, tag):
        S, info = {}, {}
        for mode in ["naive", "mask"]:
            t0 = time.time()
            Wt, b, rr = fit(X[tr], Ytr, Ttr, mode)
            S[mode] = X @ Wt + b
            info[mode] = {"iters": int(rr.nit), "conv": bool(rr.success), "min": round((time.time() - t0) / 60, 1)}
            print(tag, mode, info[mode], flush=True)
        qq = np.array([Ytr[Ttr[:, j], j].mean() if Ttr[:, j].any() else 0 for j in range(Ytr.shape[1])], np.float32)
        cv = {}
        for c in C_GRID:
            t0 = time.time()
            Wt, b, rr = fit(X[tr], Ytr, Ttr, "pu", pi=c * qq)
            Sc = X @ Wt + b
            cv[c] = (cmap_masked(Sc[va], Y[va], T[va])[0], Sc)
            info[f"pu_c{c}"] = {"iters": int(rr.nit), "conv": bool(rr.success), "min": round((time.time() - t0) / 60, 1),
                                "val_target_cmAP": cv[c][0], "val_cmAP": b12.cmap(Sc[va], Y[va])[0]}
            print(tag, "pu", c, info[f"pu_c{c}"], flush=True)
        cbest = max(cv, key=lambda c: cv[c][0])
        S["pu"] = cv[cbest][1]; info["pu_c"] = cbest
        return S, info

    rng = np.random.default_rng(1404)
    # ---------------- check (b): real labels
    S_real, info_real = run(Y[tr], T[tr], "real")
    res["real"] = {"fit": info_real, **{m: evaluate(S_real[m], f"real {m}") for m in S_real}}
    for m in ["mask", "pu"]:
        for s in ["test", "test_region"]:
            k = sp[s]
            res["real"][f"{m}_minus_naive_{s}"] = {
                "target_cmAP": boot(S_real["naive"][k], S_real[m][k], Y[k], T[k], files[k], rng),
                "cmAP": boot(S_real["naive"][k], S_real[m][k], Y[k], np.ones_like(T[k]), files[k], rng)}
            print("real", m, s, res["real"][f"{m}_minus_naive_{s}"], flush=True)

    # ---------------- check (a): simulated missing labels
    srng = np.random.default_rng(1404)
    Ys, Ts = Y[tr].copy(), T[tr].copy()
    ftr = files[tr]; hidden = []
    for f in np.unique(ftr):
        js = tgt.get(f, [])
        if len(js) >= 2:
            j = int(srng.choice(js)); rows = ftr == f
            hidden.append((f, j, int(Ys[rows, j].sum())))
            Ys[rows, j] = 0; Ts[rows, j] = False
    lost = np.zeros(len(vocab)); [lost.__setitem__(j, lost[j] + n) for _, j, n in hidden]
    frac_lost = np.where(Y[tr].sum(0) > 0, lost / np.maximum(Y[tr].sum(0), 1), 0)
    hid_cols = np.flatnonzero((frac_lost >= 0.2) & (Ys.sum(0) > 0))
    res["sim_setup"] = {"recordings_hit": len(hidden), "positives_hidden": int(lost.sum()),
                        "frac_train_pos_hidden": float(lost.sum() / Y[tr].sum()),
                        "species_with_>=20%_hidden_and_still_seen": int(len(hid_cols))}
    print("sim", res["sim_setup"], flush=True)
    S_sim, info_sim = run(Ys, Ts, "sim")
    res["sim"] = {"fit": info_sim}
    for m in S_sim:
        res["sim"][m] = {}
        for s in ["test", "test_region"]:
            k = sp[s]
            res["sim"][m][s] = {"cmAP": b12.cmap(S_sim[m][k], Y[k])[0],
                                "hidden_species_cmAP": b12.cmap(S_sim[m][k], Y[k], hid_cols)[0],
                                "n_hidden_species_in_split": b12.cmap(S_sim[m][k], Y[k], hid_cols)[1]}
        print("sim", m, res["sim"][m], flush=True)
    ALL = None
    for m in ["mask", "pu"]:
        for s in ["test", "test_region"]:
            k = sp[s]; ones = np.ones_like(T[k])
            res["sim"][f"{m}_minus_naive_{s}"] = {
                "hidden_species_cmAP": boot(S_sim["naive"][k], S_sim[m][k], Y[k], ones, files[k], rng, hid_cols),
                "cmAP": boot(S_sim["naive"][k], S_sim[m][k], Y[k], ones, files[k], rng, ALL)}
            print("sim", m, s, res["sim"][f"{m}_minus_naive_{s}"], flush=True)
    # reference: naive trained on the full (undamaged) labels = ceiling for the hidden species
    res["sim"]["naive_full_labels_hidden_species_cmAP"] = {s: b12.cmap(S_real["naive"][sp[s]], Y[sp[s]], hid_cols)[0]
                                                           for s in ["test", "test_region"]}
    np.savez_compressed(out / "scores.npz", **{f"real_{m}": v.astype(np.float16) for m, v in S_real.items()},
                        **{f"sim_{m}": v.astype(np.float16) for m, v in S_sim.items()})
    (out / "metrics.json").write_text(json.dumps(res, indent=2, default=float))
    print("DONE", flush=True)


if __name__ == "__main__":
    main(*(Path(a) for a in sys.argv[1:5]))
