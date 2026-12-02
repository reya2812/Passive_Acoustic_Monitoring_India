"""Quick win 2: per-species calibration of the fused scores (hierarchical Platt scaling, fitted on val).

Why: after fusion (b16), the three score sources (fused logit, Perch-only logit, head-only logit) are on
different scales, so species cannot be compared within a window (top-1 on single-species windows fell from
0.72 to 0.46) and one threshold rule cannot serve all species (doc 10).

Method, per species j:  z_j = a_j * s_j + b_j,  p_j = sigmoid(z_j),  a_j > 0 (a = exp(alpha)).
  1. group prior: one (a_g, b_g) per score source (fused / Perch-only / head-only), fitted on all val
     (window, species) pairs of that group;
  2. species fit: minimise val log-loss + lam * ((alpha_j - alpha_g)^2 + (b_j - b_g)^2). Species with few or
     no val positives stay near their group's prior.
  lam is chosen by 2-fold cross-fitting on val, folds grouped by recording (held-out log-loss).
Platt is monotone per species, so per-species AP (cmAP) cannot change; what can change is ranking across
species (top-1, sample-mAP, micro-AP), probability quality (log-loss, Brier, ECE) and thresholding.

Reported val numbers use the cross-fitted (out-of-fold) calibration; test and test_region use the fit on
all of val. Thresholds compared:
  per-species  val max-F1 on calibrated scores (species without usable val positives: p = 0.5)
  global       one probability threshold for all species, tuned on val micro-F1
  p >= 0.5     no tuning
Comparators: uncalibrated fusion (doc 10 thresholds), and Platt applied to Baseline A and to Perch alone.

Usage: python b18_calibration.py <repo_preprocessing_dir> <features_dir> <name_map.csv> <team_baselines_dir> <fusion_dir> <out_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import average_precision_score, precision_recall_curve

sys.path.insert(0, str(Path(__file__).parent))
import b12_team_baselines as b12  # noqa: E402
from b16_fusion import TAXA4, fuse, source_thresholds  # noqa: E402

LAMS = [1.0, 10.0, 100.0, 1000.0]
N_BINS = 15


# ------------------------------------------------------------------ Platt
def _nll(z, y):
    return np.logaddexp(0, z) - y * z


def fit_group(s, y):
    """One (alpha, b) for pooled pairs s, y (1-D)."""
    def f(t):
        a = np.exp(t[0]); z = a * s + t[1]; g = expit(z) - y
        return float(_nll(z, y).sum()), np.array([float((g * s).sum() * a), float(g.sum())])
    r = minimize(f, np.array([0.0, -3.0]), jac=True, method="L-BFGS-B")
    return r.x


def fit_platt(S, Y, group, lam, prior_pool=None):
    """S, Y: [n, C]; group: [C] int (-1 = not calibrated, kept constant). Returns alpha[C], b[C].
    prior_pool: {g: (S_pool, Y_pool)} to fit a group's prior on a larger pool of the same score type
    (used for Perch-only species: their prior comes from Perch logits of all Perch species).
    Each species' slope is bounded below by a_g / 10, so a species with few val positives cannot
    collapse to a flat (tied) score."""
    C = S.shape[1]
    pa, pb = np.zeros(C), np.full(C, -10.0)
    for g in np.unique(group[group >= 0]):
        c = np.flatnonzero(group == g)
        if prior_pool and g in prior_pool:
            Sp, Yp = prior_pool[g]
            pa[c], pb[c] = fit_group(Sp.ravel().astype(np.float64), Yp.ravel().astype(np.float64))
        else:
            pa[c], pb[c] = fit_group(S[:, c].ravel().astype(np.float64), Y[:, c].ravel().astype(np.float64))
    act = np.flatnonzero(group >= 0)
    Sa, Ya = S[:, act].astype(np.float64), Y[:, act].astype(np.float64)
    pa_, pb_ = pa[act], pb[act]

    def f(t):
        al, b = t[: len(act)], t[len(act):]
        a = np.exp(al); z = Sa * a + b; g = expit(z) - Ya
        loss = _nll(z, Ya).sum() + lam * (((al - pa_) ** 2).sum() + ((b - pb_) ** 2).sum())
        ga = (g * Sa).sum(0) * a + 2 * lam * (al - pa_); gb = g.sum(0) + 2 * lam * (b - pb_)
        return float(loss), np.concatenate([ga, gb])
    bounds = [(a0 - np.log(10), None) for a0 in pa_] + [(None, None)] * len(act)
    r = minimize(f, np.concatenate([pa_, pb_]), jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 2000})
    al, b = pa.copy(), pb.copy()
    al[act], b[act] = r.x[: len(act)], r.x[len(act):]
    return al, b


def apply(S, al, b):
    return S.astype(np.float64) * np.exp(al) + b


# ------------------------------------------------------------------ metrics
def prob_metrics(Z, Y, cols):
    z, y = Z[:, cols].ravel().astype(np.float64), Y[:, cols].ravel()
    p = expit(z)
    e = np.minimum((p * N_BINS).astype(int), N_BINS - 1)
    cnt = np.bincount(e, minlength=N_BINS); conf = np.bincount(e, p, N_BINS); acc = np.bincount(e, y, N_BINS)
    ece = float(np.abs(acc - conf).sum() / len(p))
    # ECE over the pairs the model calls likely (p >= 0.1): the part that drives detections
    hi = p >= 0.1
    e2 = e[hi]; c2 = np.bincount(e2, minlength=N_BINS); f2 = np.bincount(e2, p[hi], N_BINS); a2 = np.bincount(e2, y[hi], N_BINS)
    prec, rec, _ = precision_recall_curve(y, z)
    pr_at = {f"precision_at_recall_{r}": float(prec[rec >= r].max()) for r in (0.5, 0.6)}
    return dict(nll=float(_nll(z, y).mean()), brier=float(((p - y) ** 2).mean()), ece=ece,
                ece_p_ge_0_1=float(np.abs(a2 - f2).sum() / max(hi.sum(), 1)),
                mean_p_pos=float(p[y == 1].mean()), mean_p_neg=float(p[y == 0].mean()),
                micro_AP=float(average_precision_score(y, z)), **pr_at,
                reliability=[dict(bin=f"{i / N_BINS:.2f}-{(i + 1) / N_BINS:.2f}", n=int(cnt[i]),
                                  mean_p=float(conf[i] / cnt[i]) if cnt[i] else None,
                                  frac_pos=float(acc[i] / cnt[i]) if cnt[i] else None) for i in range(N_BINS)])


def global_threshold(Zv, Yv, cols):
    best = (-1, 0.0)
    for p in np.round(np.arange(0.05, 0.96, 0.05), 2):
        P = Zv[:, cols] >= np.log(p / (1 - p)); y = Yv[:, cols] == 1
        tp = (P & y).sum(); f1 = 2 * tp / (2 * tp + (P & ~y).sum() + (~P & y).sum())
        best = max(best, (f1, p))
    return best[1]


def paired_boot(fn, Za, Zb, Y, files, rng, n=500):
    uf, inv = np.unique(files, return_inverse=True); out = []
    for _ in range(n):
        idx = np.concatenate([np.flatnonzero(inv == i) for i in rng.integers(len(uf), size=len(uf))])
        out.append(fn(Zb[idx], Y[idx]) - fn(Za[idx], Y[idx]))
    o = np.array(out)
    return [float(np.nanpercentile(o, 2.5)), float(np.nanpercentile(o, 97.5)), float(np.mean(o > 0))]


def within_window(Z, Y):
    lab = Y.sum(1) > 0
    single = Y.sum(1) == 1
    tr = Y[single].argmax(1)
    top1 = float(((Z[single] > Z[single, tr][:, None]).sum(1) == 0).mean())
    from sklearn.metrics import label_ranking_average_precision_score as lrap
    return top1, float(lrap(Y[lab], Z[lab]))


# ------------------------------------------------------------------ main
def main(repo, feat, map_csv, base, fdir, out):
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
    h = np.load(base / "heads.npz")
    assert np.allclose(h["mu"], mu) and np.allclose(h["sd"], sd)
    H = ((emb - mu) / sd) @ h["WA"] + h["bA"]
    del emb
    seen = Y[tr].sum(0) > 0
    taxon = vocab["taxon_class"].to_numpy()
    tax4 = np.where(np.isin(taxon, TAXA4[:3]), taxon, "other")
    files = W["file"].to_numpy()

    # rebuild Fusion(A) with the weights b16 picked on val, and check it
    fm = json.loads((fdir / "metrics.json").read_text())
    assert fm["picked"]["A"] == "A_raw_taxon"
    wt = np.array([fm["val_search"]["A_raw_taxon"]["per_taxon"][t]["w"] for t in tax4], np.float32)
    F = fuse(P, H, wt, has_p, seen, "raw", None)
    vf = b12.cmap(F[va], Y[va])[0]
    assert abs(vf - fm["val_search"]["A_raw_taxon"]["val_cmAP"]) < 1e-6, vf
    th_raw = source_thresholds(F[va], Y[va], P[va], has_p, seen)

    # score sources -> calibration groups (-1: constant score, not calibrated)
    g_fuse = np.where(has_p & seen, 0, np.where(has_p, 1, np.where(seen, 2, -1)))
    models = {"Fusion_A": (F, g_fuse, seen | has_p),
              "A": (H, np.where(seen, 0, -1), seen),
              "Perch_logits": (np.nan_to_num(P, nan=-50.0), np.where(has_p, 0, -1), has_p)}
    pc_all = np.flatnonzero(has_p)
    pools = {"Fusion_A": lambda rows: {1: (P[rows][:, pc_all], Y[rows][:, pc_all])}}

    # lam by 2-fold cross-fitting on val, folds grouped by recording
    vidx = np.flatnonzero(va)
    vf_ = files[vidx]; uf = np.unique(vf_)
    rng = np.random.default_rng(1404)
    fold_of = dict(zip(uf, rng.permutation(len(uf)) % 2))
    fold = np.array([fold_of[f] for f in vf_])
    res = {"setup": {"lams": LAMS, "groups_fusion": {"fused": int((g_fuse == 0).sum()), "perch_only": int((g_fuse == 1).sum()),
                                                      "head_only": int((g_fuse == 2).sum()), "constant": int((g_fuse == -1).sum())},
                     "val_folds_recordings": [int((np.array(list(fold_of.values())) == k).sum()) for k in (0, 1)]}}
    Z, Zval_oof = {}, {}
    for name, (S, grp, info) in models.items():
        Sv, Yv = S[vidx], Y[vidx]
        cv = {}
        for lam in LAMS:
            oof = np.zeros(Sv.shape)
            for k in (0, 1):
                pp = pools[name](vidx[fold != k]) if name in pools else None
                al, b = fit_platt(Sv[fold != k], Yv[fold != k], grp, lam, pp)
                oof[fold == k] = apply(Sv[fold == k], al, b)
            cols = np.flatnonzero(grp >= 0)
            cv[lam] = (float(_nll(oof[:, cols].astype(np.float64), Yv[:, cols]).mean()), oof)
        lam = min(cv, key=lambda l: cv[l][0])
        al, b = fit_platt(Sv, Yv, grp, lam, pools[name](vidx) if name in pools else None)
        Z[name] = apply(S, al, b)
        Zval_oof[name] = cv[lam][1]
        res["setup"][f"{name}_lam"] = lam
        res["setup"][f"{name}_cv_nll"] = {str(k): v[0] for k, v in cv.items()}
        res["setup"][f"{name}_a_median"] = float(np.median(np.exp(al[grp >= 0])))
        res["setup"][f"{name}_a_min"] = float(np.exp(al[grp >= 0]).min())
        # Platt is monotone per species, so per-species AP must not change (guards against tied scores)
        for s_ in ["test", "test_region"]:
            c0, c1 = b12.cmap(S[sp[s_]], Y[sp[s_]], np.flatnonzero(info))[0], b12.cmap(Z[name][sp[s_]], Y[sp[s_]], np.flatnonzero(info))[0]
            assert abs(c0 - c1) < 1e-4, (name, s_, c0, c1)
        print(f"{name}: lam={lam} cv nll {[round(v[0], 5) for v in cv.values()]}", flush=True)
        np.savez(out / f"platt_{name}.npz", alpha=al, b=b, group=grp, lam=lam)

    # evaluation
    def ev(name, S, th, info, split, Sval_override=None):
        m = sp[split]
        Sx = Sval_override if (split == "val" and Sval_override is not None) else S[m]
        Yx = Y[m]
        cols = np.flatnonzero(info) if name.startswith("Perch") else np.arange(len(vocab))
        r, _ = b12.evaluate(Sx[:, cols], Yx[:, cols], th[cols], W[m].reset_index(drop=True), taxon[cols], seen[cols])
        keep = {k: r[k] for k in ["cmAP", "sample_mAP", "top1_single", "top5_single", "precision", "recall", "micro_F1",
                                  "macro_F1", "empty_windows_any_detection", "Aves_cmAP", "Amphibia_cmAP", "Mammalia_cmAP"]}
        keep["slices_recall"] = {k: v["recall"] for k, v in r["slices"].items()}
        return keep

    rows = {}
    # uncalibrated fusion, exactly as doc 10
    rows["Fusion_A raw (doc 10)"] = {s: ev("Fusion_A", F, th_raw, None, s) for s in ["val", "test", "test_region"]}
    for name, (S, grp, info) in models.items():
        Zc = Z[name]
        th_pc = b12.thresholds(Zc[va], Y[va], info, fallback="zero")
        if name.startswith("Perch"):  # keep Perch on its own classes
            th_pc = np.where(info, th_pc, np.inf)
        pg = global_threshold(Zc[va], Y[va], np.flatnonzero(info))
        th_g = np.where(info, np.log(pg / (1 - pg)), np.inf)
        th_h = np.where(info, 0.0, np.inf)
        for lab, th in [("per-species", th_pc), (f"global p>={pg}", th_g), ("p>=0.5", th_h)]:
            rows[f"{name} cal, {lab}"] = {s: ev(name, Zc, th, info, s, Zval_oof[name]) for s in ["val", "test", "test_region"]}
        res[f"{name}_global_p"] = pg
        cols = np.flatnonzero(info)
        res[f"{name}_prob"] = {s: prob_metrics(Zval_oof[name] if s == "val" else Zc[sp[s]], Y[sp[s]], cols)
                               for s in ["val", "test", "test_region"]}
        print(name, {s: {k: round(v, 4) for k, v in res[f"{name}_prob"][s].items() if k != "reliability"} for s in ["test"]}, flush=True)
    res["rows"] = rows

    # raw fusion probability quality, for reference: a single pooled Platt per group is the best one can do
    # without per-species parameters; here we only report micro-AP of the raw scores (scale-dependent)
    cols = np.flatnonzero(seen | has_p)
    res["Fusion_A_raw_micro_AP"] = {s: float(average_precision_score(Y[sp[s]][:, cols].ravel(), F[sp[s]][:, cols].ravel()))
                                    for s in ["val", "test", "test_region"]}

    # paired bootstrap (test, test_region): calibrated vs raw fusion on within-window ranking and micro-AP
    rng = np.random.default_rng(1404)
    for s in ["test", "test_region"]:
        m = sp[s]
        res[f"bootstrap_{s}"] = {
            "top1_cal_minus_raw": paired_boot(lambda Zx, Yx: within_window(Zx, Yx)[0], F[m], Z["Fusion_A"][m], Y[m], files[m], rng),
            "sampleMAP_cal_minus_raw": paired_boot(lambda Zx, Yx: within_window(Zx, Yx)[1], F[m], Z["Fusion_A"][m], Y[m], files[m], rng),
            "microAP_cal_minus_raw": paired_boot(lambda Zx, Yx: average_precision_score(Yx[:, cols].ravel(), Zx[:, cols].ravel()),
                                                 F[m], Z["Fusion_A"][m], Y[m], files[m], rng)}
        print(s, res[f"bootstrap_{s}"], flush=True)

    for k, v in rows.items():
        print(f"{k:40} " + " | ".join(f"{s}: cmAP {v[s]['cmAP']:.3f} top1 {v[s]['top1_single']:.3f} sMAP {v[s]['sample_mAP']:.3f} "
                                      f"P {v[s]['precision']:.3f} R {v[s]['recall']:.3f} F1 {v[s]['micro_F1']:.3f} "
                                      f"empty {v[s]['empty_windows_any_detection']:.2f}" for s in ["test", "test_region"]), flush=True)
    np.savez_compressed(out / "scores.npz", Fusion_A_cal=Z["Fusion_A"].astype(np.float32),
                        window_id=W["window_id"].to_numpy().astype(str), split=W["split"].to_numpy().astype(str))
    (out / "metrics.json").write_text(json.dumps(res, indent=2, default=float))
    print("DONE", flush=True)


if __name__ == "__main__":
    main(*(Path(a) for a in sys.argv[1:7]))
