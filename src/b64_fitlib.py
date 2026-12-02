"""Doc 48: shared fit / evaluation helpers, identical in maths to b47 (doc 31/36), factored for reuse.

Base(repo, tdir, lfdir) loads windows, labels, P (Perch logits), H (Head A; out-of-fold on train), LF (LF-1),
fcols (fused species), splits, the fusion-fitting train subset, taxa, CSR rows.
fit(base, extra, lams) -> {lam: (val cmAP, S, Wt)} for  s = a P + c H + sum(extra) + b  (weights >= 0, shrunk to
taxon-pooled weights by lam; Perch-only species use taxon weights without H) — exactly b47's candidate fit.
calibrate(base, S, cols) -> hierarchical Platt on val (taxon groups, lam by 2-fold recording CV) + global threshold
on val (b18 functions) -> detection metrics on test / test_region.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import b12_team_baselines as b12  # noqa: E402
from b16_fusion import TAXA4  # noqa: E402
from b41_split_scores import window_subset  # noqa: E402
from b42_split_ensemble import LAMS, SEED, load_kind, bal_w, fit_w, feats, csr, boot_mean_diff  # noqa: E402
import b18_calibration as b18  # noqa: E402


class Base:
    def __init__(self, repo, tdir, lfdir):
        W, Y, vocab = b12.load_windows(repo)
        self.W, self.Y, self.vocab = W, Y, vocab
        self.wid = W["window_id"].to_numpy().astype(str)
        zt, zl = np.load(tdir / "scores.npz"), np.load(lfdir / "scores.npz")
        assert (zt["window_id"] == self.wid).all() and (zl["window_id"] == self.wid).all()
        self.P, self.H, self.LF = (zt["Perch_logits"].astype(np.float64), zt["A"].astype(np.float64),
                                   zl["LF1"].astype(np.float64))
        self.fcols = np.load(lfdir / "params.npz")["fcols"]
        self.sp = {s: (W.split == s).to_numpy() for s in b12.SPLITS}
        sub = np.zeros(len(W), bool); sub[window_subset(W).index] = True
        self.tr_rows = np.flatnonzero(self.sp["train"] & sub)
        tri = np.flatnonzero(self.sp["train"])
        self.Htr = self.H.copy(); self.Htr[tri] = np.load(lfdir / "H_oof_train.npy")
        self.has_p = ~np.isnan(self.P).all(0); self.seen = Y[self.sp["train"]].sum(0) > 0
        self.inf = self.has_p | self.seen
        taxon = vocab["taxon_class"].to_numpy(); self.taxon = taxon
        self.tax4 = np.where(np.isin(taxon, TAXA4[:3]), taxon, "other")
        self.pocols = np.flatnonzero(self.has_p & ~self.seen)
        self.ev = self.sp["val"] | self.sp["test"] | self.sp["test_region"]
        self.files = W["file"].to_numpy()
        er = np.flatnonzero(self.sp["test"] | self.sp["test_region"])
        self.multi = er[(Y[er][:, self.inf].sum(1) >= 2)]
        self.Ytr = Y[self.tr_rows][:, self.fcols].astype(np.float64)
        self.WT = bal_w(self.Ytr); self.tf = self.tax4[self.fcols]

    def kind(self, d, k, fill="P"):
        r = load_kind(Path(d), k, self.wid)
        if r is None:
            return None
        mx, mn = (a.astype(np.float64) for a in r)
        if fill == "P":
            mx = np.where(np.isnan(mx), self.P, mx); mn = np.where(np.isnan(mn), self.P, mn)
        return mx, mn


def fit(B, extra, lams=LAMS):
    """extra: list of [n, C] arrays (NaN -> 0, as b47). Returns {lam: (val cmAP, S, Wt)}."""
    F_list = [np.nan_to_num(a, nan=0.0) for a in [B.P, B.Htr] + list(extra)]
    Ztr = feats([a[:, B.fcols] for a in F_list], B.tr_rows)
    pri = {t: fit_w(Ztr[:, B.tf == t].reshape(-1, Ztr.shape[2]), B.Ytr[:, B.tf == t].ravel(),
                    (B.WT[:, B.tf == t] / (B.tf == t).sum()).ravel()) for t in np.unique(B.tf)}
    rows = np.flatnonzero(B.ev)
    Zev = feats([a[:, B.fcols] for a in F_list], rows)
    out = {}
    for lam in lams:
        Wt = np.stack([fit_w(Ztr[:, jj], B.Ytr[:, jj], B.WT[:, jj], prior=pri[B.tf[jj]], lam=lam, x0=pri[B.tf[jj]].copy())
                       for jj in range(len(B.fcols))])
        S = B.LF.copy()
        S[rows[:, None], B.fcols[None, :]] = (Zev * Wt[None]).sum(-1)
        for j in B.pocols:
            p_ = pri.get(B.tax4[j])
            if p_ is None:
                continue
            Zj = np.stack([F_list[0][rows, j], np.zeros(len(rows))] + [a[rows, j] for a in F_list[2:]] +
                          [np.ones(len(rows))], -1)
            S[rows, j] = Zj @ p_
        out[lam] = (b12.cmap(S[B.sp["val"]], B.Y[B.sp["val"]])[0], S, Wt)
    return out


def best(fitres):
    lam = max(fitres, key=lambda l: fitres[l][0])
    return lam, fitres[lam]


def cm(B, S, split, cols=None):
    m = B.sp[split]
    return b12.cmap(S[m], B.Y[m], cols)[0]


def diff(B, S_ref, S_new, split, rng, cols=None):
    m = B.sp[split]
    Sa, Sb, Ym = S_ref[m], S_new[m], B.Y[m]
    if cols is not None:
        Sa, Sb, Ym = Sa[:, cols], Sb[:, cols], Ym[:, cols]
    bt = b12.bootstrap(Sa, Sb, Ym, B.files[m], rng)
    return {"diff": b12.cmap(Sb, Ym)[0] - b12.cmap(Sa, Ym)[0], "ci95": bt["B_minus_A_ci95"]}


def csr_diff(B, S_new, S_ref, rng):
    c = csr(S_new, B.Y, B.inf, B.multi, S_new[B.sp["val"]]); cb = csr(S_ref, B.Y, B.inf, B.multi, S_ref[B.sp["val"]])
    return boot_mean_diff(c, cb, B.files[B.multi], rng)


def taxa_cm(B, S, split):
    return {t: cm(B, S, split, np.flatnonzero(B.tax4 == t)) for t in TAXA4[:3]}


def calibrate(B, S, cols, seed=SEED):
    """Hierarchical Platt (groups = taxon) fitted on val, lam by 2-fold CV grouped by recording; one global
    threshold on val (max micro-F1). Returns detection metrics on test / test_region for species `cols`."""
    va = np.flatnonzero(B.sp["val"])
    Sv, Yv = np.nan_to_num(S[va], nan=-30.0), B.Y[va]
    grp = np.full(S.shape[1], -1); gmap = {t: i for i, t in enumerate(TAXA4)}
    grp[cols] = [gmap[t] for t in B.tax4[cols]]
    uf = np.unique(B.files[va]); rng = np.random.default_rng(seed)
    fold_of = dict(zip(uf, rng.permutation(len(uf)) % 2)); fold = np.array([fold_of[f] for f in B.files[va]])
    cvl = {}
    for lam in [0.1, 1.0, 10.0]:
        oof = np.zeros_like(Sv)
        for k in (0, 1):
            al, b = b18.fit_platt(Sv[fold != k], Yv[fold != k], grp, lam)
            oof[fold == k] = b18.apply(Sv[fold == k], al, b)
        cvl[lam] = float(b18._nll(oof[:, cols], Yv[:, cols]).mean())
    lam = min(cvl, key=cvl.get)
    al, b = b18.fit_platt(Sv, Yv, grp, lam)
    pth = b18.global_threshold(b18.apply(Sv, al, b), Yv, cols)
    zt = np.log(pth / (1 - pth)); res = {"platt_lam": lam, "threshold_p": pth}
    for s in ["test", "test_region"]:
        m = B.sp[s]; Z = b18.apply(np.nan_to_num(S[m], nan=-30.0), al, b)[:, cols]; Ym = B.Y[m][:, cols] == 1
        D = Z >= zt; tp = (D & Ym).sum(); fp = (D & ~Ym).sum(); fn = (~D & Ym).sum()
        empty = B.Y[m].sum(1) == 0
        res[s] = {"precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1), "F1": 2 * tp / max(2 * tp + fp + fn, 1),
                  "empty_windows_with_detection": float(D[empty].any(1).mean()), "n_species": int(len(cols))}
    return res
