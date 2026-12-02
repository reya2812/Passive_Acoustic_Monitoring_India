"""Doc 16: learnable / context-aware calibration on top of the doc 11 system (meeting point 1).

Variants (all fitted on val only, on the doc 11 calibrated logit z, informative species only):
  V0  doc 11: one global p (re-tuned here on the same grid, >=)
  V1  shrunk per-species threshold: t_j = t_g + n_j/(n_j+k) (t_j_maxF1 - t_g), k in {1,3,10,30,100}
  V2  one threshold per (taxon x score source) group; groups with < 20 val positives use the global one
  V3  pooled logistic recalibration: z' = f(z, species traits, window context), then a global p
  V4  V3 with window context only
Selection: 2-fold cross-fitting on val, folds grouped by recording; every quantity is fitted on one fold and
scored on the other; the pick is the variant with the best pooled out-of-fold micro-F1. Then each variant is
refitted on all val and evaluated on test / test_region, with a paired bootstrap over recordings (500) vs V0.

Usage: python b29_learnable_calibration.py <repo_preprocessing_dir> <name_map.csv> <team_scores_dir> <cal_dir> <out_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).parent))
import b12_team_baselines as b12  # noqa: E402
from b16_fusion import TAXA4  # noqa: E402
from b18_calibration import within_window  # noqa: E402

GRID = np.round(np.arange(0.05, 0.96, 0.05), 2)
LGRID = np.log(GRID / (1 - GRID))
KS = [1, 3, 10, 30, 100]
SEED, N_BOOT = 1404, 500
VARIANTS = ["V0", "V1", "V2", "V3", "V4"]


# ------------------------------------------------------------------ metrics
def det(Z, Y, T, empty):
    D = Z >= T[None, :]; y = Y == 1
    tp, fp, fn = int((D & y).sum()), int((D & ~y).sum()), int((~D & y).sum())
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    return {"precision": p, "recall": r, "micro_F1": 2 * p * r / max(p + r, 1e-12),
            "empty_FP": float(D[empty].any(1).mean()) if empty.any() else np.nan, "tp": tp, "fp": fp, "fn": fn}


def f1_of(Z, Y, T):
    D = Z >= T[None, :]; y = Y == 1
    tp = (D & y).sum()
    return 2 * tp / max(2 * tp + (D & ~y).sum() + (~D & y).sum(), 1)


def best_global(Z, Y):
    f = [f1_of(Z, Y, np.full(Z.shape[1], t)) for t in LGRID]
    return float(LGRID[int(np.argmax(f))])


def species_maxf1(Z, Y, tg):
    """Per-column max-F1 threshold on the grid; columns without positives keep tg. Also returns n_pos."""
    n = Y.sum(0); T = np.full(Z.shape[1], tg)
    for j in np.flatnonzero(n > 0):
        z, y = Z[:, j], Y[:, j] == 1
        f = [2 * (y & (z >= t)).sum() / max(y.sum() + (z >= t).sum(), 1) for t in LGRID]
        T[j] = LGRID[int(np.argmax(f))]
    return T, n


# ------------------------------------------------------------------ variants
def fit_v1(Z, Y, k):
    tg = best_global(Z, Y)
    Tj, n = species_maxf1(Z, Y, tg)
    return lambda Zx, ctx: (Zx, tg + n / (n + k) * (Tj - tg))


def fit_v2(Z, Y, grp):
    tg = best_global(Z, Y); T = np.full(Z.shape[1], tg); used = {}
    for g in np.unique(grp):
        c = grp == g
        if Y[:, c].sum() >= 20:
            T[c] = best_global(Z[:, c], Y[:, c]); used[str(g)] = float(1 / (1 + np.exp(-T[c][0])))
    return (lambda Zx, ctx: (Zx, T)), used


def context(Z, rms, th03):
    """Label-free window context for every (window, column) pair -> dict of [n, C] arrays."""
    above = Z >= th03
    n_above = above.sum(1, keepdims=True) - above
    srt = np.sort(Z, 1); top1, top2 = srt[:, -1:], srt[:, -2:-1]
    max_other = np.where(Z >= top1, top2, top1)
    return {"n_other_above": np.log1p(n_above), "max_other": max_other, "rel_to_top": Z - top1,
            "rms": np.broadcast_to(rms[:, None], Z.shape)}


def design(Z, ctx, spf, use_species):
    cols = [Z.ravel()] + [ctx[k].ravel() for k in ["n_other_above", "max_other", "rel_to_top", "rms"]]
    if use_species:
        cols += [np.broadcast_to(spf[:, i][None, :], Z.shape).ravel() for i in range(spf.shape[1])]
    return np.stack(cols, 1).astype(np.float32)


def fit_v34(Z, Y, ctx, spf, use_species):
    X = design(Z, ctx, spf, use_species)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    m = LogisticRegression(C=1.0, max_iter=300).fit((X - mu) / sd, Y.ravel())
    def pred(Zx, cx):
        z2 = m.decision_function((design(Zx, cx, spf, use_species) - mu) / sd).reshape(Zx.shape)
        return z2
    tg = best_global(pred(Z, ctx), Y)
    coef = dict(zip(["z", "n_other_above", "max_other", "rel_to_top", "rms"] +
                    (["log_train", "has_perch", "seen", "src_perch_only", "src_head_only", "tax_frog",
                      "tax_mammal", "tax_other"] if use_species else []), (m.coef_[0] / sd).round(4).tolist()))
    return (lambda Zx, cx: (pred(Zx, cx), np.full(Zx.shape[1], tg))), coef


# ------------------------------------------------------------------ main
def main(repo, map_csv, tdir, cdir, out):
    out.mkdir(parents=True, exist_ok=True)
    W, Y, vocab = b12.load_windows(repo)
    wid = W["window_id"].to_numpy().astype(str)
    zc = np.load(cdir / "scores.npz"); assert (zc["window_id"] == wid).all()
    Zall = zc["Fusion_A_cal"].astype(np.float64)
    nm = pd.read_csv(map_csv, dtype={"perch_idx": str})
    pidx = dict(zip(nm["class_key"], nm["perch_idx"].fillna("")))
    has_p = np.array([bool(pidx.get(k, "")) for k in vocab["species_key"]])
    sp = {s: (W["split"] == s).to_numpy() for s in b12.SPLITS}
    ntr = Y[sp["train"]].sum(0); seen = ntr > 0
    cols = np.flatnonzero(seen | has_p)
    taxon = vocab["taxon_class"].to_numpy()
    tax4 = np.where(np.isin(taxon, TAXA4[:3]), taxon, "other")[cols]
    src = np.where(has_p & seen, "fused", np.where(has_p, "perch_only", "head_only"))[cols]
    grp = np.array([f"{t}|{s}" for t, s in zip(tax4, src)])
    spf = np.stack([np.log1p(ntr[cols]), has_p[cols], seen[cols], src == "perch_only", src == "head_only",
                    tax4 == "Amphibia", tax4 == "Mammalia", tax4 == "other"], 1).astype(np.float32)
    rms_all = W["rms_dbfs"].to_numpy(np.float64)
    rms_mu, rms_sd = rms_all[sp["val"]].mean(), rms_all[sp["val"]].std()
    rms_all = (rms_all - rms_mu) / rms_sd
    th03 = np.log(0.3 / 0.7)

    def S(m):
        Zm = Zall[m][:, cols]
        return Zm, Y[m][:, cols], context(Zm, rms_all[m], th03), (Y[m].sum(1) == 0)

    def fitter(name, Z, Yv, ctx, k=None):
        if name == "V0":
            tg = best_global(Z, Yv); return (lambda Zx, cx: (Zx, np.full(Zx.shape[1], tg))), {"p": float(1 / (1 + np.exp(-tg)))}
        if name == "V1":
            return fit_v1(Z, Yv, k), {"k": k}
        if name == "V2":
            return fit_v2(Z, Yv, grp)
        return fit_v34(Z, Yv, ctx, spf, name == "V3")

    # ---- cross-fitting on val
    vi = np.flatnonzero(sp["val"]); files = W["file"].to_numpy()[vi]
    uf = np.unique(files); rng = np.random.default_rng(SEED); rng.shuffle(uf)
    fold = np.isin(files, uf[: len(uf) // 2]).astype(int)
    Zv, Yv, cv, ev = S(sp["val"])
    oof = {}
    def run_oof(name, k=None):
        Dz, Dt = np.zeros_like(Zv), np.zeros_like(Zv)
        for f in (0, 1):
            a, b = fold == f, fold != f
            ca = {kk: v[a] for kk, v in cv.items()}; cb = {kk: v[b] for kk, v in cv.items()}
            fn, _ = fitter(name, Zv[a], Yv[a], ca, k)
            z2, T = fn(Zv[b], cb); Dz[b] = z2; Dt[b] = T
        D = Dz >= Dt; y = Yv == 1
        tp, fp, fn_ = (D & y).sum(), (D & ~y).sum(), (~D & y).sum()
        p = tp / max(tp + fp, 1); r = tp / max(tp + fn_, 1)
        return {"micro_F1": 2 * p * r / max(p + r, 1e-12), "precision": p, "recall": r,
                "empty_FP": float(D[ev].any(1).mean())}
    k_scores = {k: run_oof("V1", k) for k in KS}
    kbest = max(KS, key=lambda k: k_scores[k]["micro_F1"])
    for v in VARIANTS:
        oof[v] = k_scores[kbest] if v == "V1" else run_oof(v)
        print("OOF", v, json.dumps(oof[v], default=float), flush=True)
    pick = max(VARIANTS[1:], key=lambda v: oof[v]["micro_F1"])
    print("k scores", {k: round(v["micro_F1"], 4) for k, v in k_scores.items()}, "kbest", kbest, "PICK", pick, flush=True)

    # ---- refit on all val, evaluate
    fits, info = {}, {}
    for v in VARIANTS:
        fits[v], info[v] = fitter(v, Zv, Yv, cv, kbest)
    res = {"oof_val": oof, "V1_k_scores": {str(k): v for k, v in k_scores.items()}, "k": kbest, "pick": pick,
           "fit_info": info, "eval": {}}
    rngb = np.random.default_rng(SEED)
    for s in ["val", "test", "test_region"]:
        Zs, Ys, cs, es = S(sp[s])
        fs = W["file"].to_numpy()[sp[s]]
        out_s = {}
        preds = {v: fits[v](Zs, cs) for v in VARIANTS}
        for v, (z2, T) in preds.items():
            full = Zall[sp[s]].copy(); full[:, cols] = z2
            out_s[v] = {**det(z2, Ys, T, es), "cmAP": b12.cmap(full, Y[sp[s]])[0],
                        "top1": within_window(full, Y[sp[s]])[0]}
        if s != "val":
            uf_, inv = np.unique(fs, return_inverse=True)
            draws = [np.concatenate([np.flatnonzero(inv == i) for i in rngb.integers(len(uf_), size=len(uf_))])
                     for _ in range(N_BOOT)]
            z0, T0 = preds["V0"]
            for v in VARIANTS[1:]:
                z2, T = preds[v]
                d = np.array([f1_of(z2[ix], Ys[ix], T) - f1_of(z0[ix], Ys[ix], T0) for ix in draws])
                out_s[v]["F1_minus_V0"] = {"diff": out_s[v]["micro_F1"] - out_s["V0"]["micro_F1"],
                                           "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                                           "P>0": float((d > 0).mean())}
        res["eval"][s] = out_s
        print(s, json.dumps({v: {k: (round(x, 4) if isinstance(x, float) else x) for k, x in r.items()}
                             for v, r in out_s.items()}, default=float), flush=True)
    (out / "metrics.json").write_text(json.dumps(res, indent=2, default=float))
    print("DONE", flush=True)


if __name__ == "__main__":
    main(*(Path(a) for a in sys.argv[1:6]))
