"""Doc 31 (step 1): two-branch system with human (oracle) boxes vs the NONE refit control and LF-1.

Per fused species j:  s = a P + c H + d Bmax + e Bmean + b  (weights >= 0, balanced BCE on the train subset,
H = out-of-fold head logits on train, shrunk to taxon-pooled weights by lam). Windows without boxes: Bmax = Bmean = P.
Candidates: SIL, V5, BOTH (and NONE = control without box features); val picks candidate x lam by val cmAP.
Decision (pre-registered in doc 31), pick minus NONE:
  GO    test cmAP >= +0.02 & CI lo > 0, or CSR >= +0.05 & CI lo > 0; and test_region cmAP >= -0.01
  WEAK  some gain with CI lo > 0 below those sizes (or test_region fails)
  STOP  no gain with CI lo > 0

Usage: python b47_oracle_eval.py <repo> <team_baselines_dir> <learned_fusion_dir> <box_scores_dir> <out_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import b12_team_baselines as b12  # noqa: E402
from b16_fusion import TAXA4  # noqa: E402
from b41_split_scores import window_subset  # noqa: E402
from b42_split_ensemble import LAMS, SEED, load_kind, bal_w, fit_w, feats, csr, boot_mean_diff  # noqa: E402


def main(repo, tdir, lfdir, bdir, out):
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "run.log", "a")
    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()
    W, Y, vocab = b12.load_windows(repo)
    wid = W["window_id"].to_numpy().astype(str)
    zt, zl = np.load(tdir / "scores.npz"), np.load(lfdir / "scores.npz")
    assert (zt["window_id"] == wid).all() and (zl["window_id"] == wid).all()
    P, H, LF = (zt["Perch_logits"].astype(np.float64), zt["A"].astype(np.float64), zl["LF1"].astype(np.float64))
    fcols = np.load(lfdir / "params.npz")["fcols"]
    sp = {s: (W.split == s).to_numpy() for s in b12.SPLITS}
    sub = np.zeros(len(W), bool); sub[window_subset(W).index] = True
    tr_rows = np.flatnonzero(sp["train"] & sub)
    tri = np.flatnonzero(sp["train"])
    Htr = H.copy(); Htr[tri] = np.load(lfdir / "H_oof_train.npy")
    has_p = ~np.isnan(P).all(0); seen = Y[sp["train"]].sum(0) > 0; inf = has_p | seen
    taxon = vocab["taxon_class"].to_numpy(); tax4 = np.where(np.isin(taxon, TAXA4[:3]), taxon, "other")
    pocols = np.flatnonzero(has_p & ~seen)
    ev = sp["val"] | sp["test"] | sp["test_region"]
    kinds = {}
    for k in ["SIL", "V5", "BN", "MX", "MXF"]:
        r = load_kind(bdir, k, wid)
        if r is None:
            continue
        mx, mn = (a.astype(np.float64) for a in r)
        hasbox = ~np.isnan(mx[:, fcols[0]])
        log(f"{k}: windows with boxes  train-subset {hasbox[tr_rows].mean():.3f}  val {hasbox[sp['val']].mean():.3f}  "
            f"test {hasbox[sp['test']].mean():.3f}  region {hasbox[sp['test_region']].mean():.3f}")
        mx = np.where(np.isnan(mx), P, mx); mn = np.where(np.isnan(mn), P, mn)   # no call / no BirdNET label -> whole clip
        kinds[k] = (mx, mn)
    files = W["file"].to_numpy(); rng = np.random.default_rng(SEED)
    res = {"kinds": list(kinds)}

    def evaluate(S, ref):
        r = {}
        for s in ["val", "test", "test_region"]:
            m = sp[s]
            r[s] = {"cmAP": b12.cmap(S[m], Y[m])[0],
                    **{f"cmAP_{t}": b12.cmap(S[m], Y[m], np.flatnonzero(tax4 == t))[0] for t in TAXA4[:3]}}
            if s != "val":
                for nm_, R in ref.items():
                    bt = b12.bootstrap(R[m], S[m], Y[m], files[m], rng)
                    r[s][f"minus_{nm_}"] = {"diff": r[s]["cmAP"] - b12.cmap(R[m], Y[m])[0],
                                            "ci95": bt["B_minus_A_ci95"], "P>0": bt["P(B>A)"]}
        return r

    eval_rows = np.flatnonzero(sp["test"] | sp["test_region"])
    multi = eval_rows[(Y[eval_rows][:, inf].sum(1) >= 2)]
    ot = W["overlap_type"].to_numpy()[multi]

    def csr_cmp(S, R):
        c = csr(S, Y, inf, multi, S[sp["val"]]); cb = csr(R, Y, inf, multi, R[sp["val"]])
        o = {"all": boot_mean_diff(c, cb, files[multi], rng)}
        for t in ["none", "time_only", "time_freq"]:
            m = ot == t
            if m.sum() > 5:
                o[t] = boot_mean_diff(c[m], cb[m], files[multi][m], rng)
        return o

    combos = {k: [k] for k in kinds}
    if len(kinds) == 2:
        combos["BOTH"] = list(kinds)
    elif len(kinds) == 3:
        combos["V5+BN"] = ["V5", "BN"]
    combos["NONE"] = []
    Ytr = Y[tr_rows][:, fcols].astype(np.float64); WT = bal_w(Ytr); tf = tax4[fcols]
    rows = np.flatnonzero(ev); cands = {}
    for cname, ks in combos.items():
        F_list = [np.nan_to_num(a, nan=0.0) for a in [P, Htr] + [a for k in ks for a in kinds[k]]]
        Ztr = feats([a[:, fcols] for a in F_list], tr_rows)
        pri = {t: fit_w(Ztr[:, tf == t].reshape(-1, Ztr.shape[2]), Ytr[:, tf == t].ravel(),
                        (WT[:, tf == t] / (tf == t).sum()).ravel()) for t in np.unique(tf)}
        Zev = feats([a[:, fcols] for a in F_list], rows)
        for lam in LAMS:
            Wt = np.stack([fit_w(Ztr[:, jj], Ytr[:, jj], WT[:, jj], prior=pri[tf[jj]], lam=lam, x0=pri[tf[jj]].copy())
                           for jj in range(len(fcols))])
            S = LF.copy()
            S[rows[:, None], fcols[None, :]] = (Zev * Wt[None]).sum(-1)
            for j in pocols:                                            # Perch-only: taxon weights, no H
                p_ = pri.get(tax4[j])
                if p_ is None:
                    continue
                Zj = np.stack([F_list[0][rows, j], np.zeros(len(rows))] + [a[rows, j] for a in F_list[2:]] +
                              [np.ones(len(rows))], -1)
                S[rows, j] = Zj @ p_
            v = b12.cmap(S[sp["val"]], Y[sp["val"]])[0]
            cands[(cname, lam)] = (v, S, Wt)
            log(f"{cname} lam {lam}: val cmAP {v:.4f}")
    v_lf = b12.cmap(LF[sp["val"]], Y[sp["val"]])[0]
    pick = max([k for k in cands if k[0] != "NONE"], key=lambda k: cands[k][0])
    lnone = max(LAMS, key=lambda l: cands[("NONE", l)][0]); S_none = cands[("NONE", lnone)][1]
    log(f"val cmAP LF-1 {v_lf:.4f}; NONE best lam {lnone} ({cands[('NONE', lnone)][0]:.4f}); "
        f"PICK {pick[0]} lam {pick[1]} ({cands[pick][0]:.4f})")
    res["val"] = {f"{c}_lam{l}": v[0] for (c, l), v in cands.items()}; res["val"]["LF1"] = v_lf
    res["pick"] = {"cand": pick[0], "lam": pick[1]}; res["none_lam"] = lnone

    ref = {"NONE": S_none, "LF1": LF}
    out_all = {}
    for c in combos:
        lb = pick[1] if c == pick[0] else max(LAMS, key=lambda l: cands[(c, l)][0])
        S, Wt = cands[(c, lb)][1], cands[(c, lb)][2]
        e = evaluate(S, ref if c != "NONE" else {"LF1": LF})
        e["CSR_vs_NONE"] = csr_cmp(S, S_none) if c != "NONE" else None
        e["CSR_vs_LF1"] = csr_cmp(S, LF)
        names = ["P", "H"] + [f"{k}_{s}" for k in combos[c] for s in ("max", "mean")]
        e["weights_median_by_taxon"] = {t: dict(zip(names, np.median(Wt[tf == t, :-1], 0).round(3).tolist()))
                                        for t in np.unique(tf)}
        e["lam"] = lb
        out_all[c] = e
    res["candidates"] = out_all
    e = out_all[pick[0]]
    t, g, rr = e["test"]["minus_NONE"], e["test_region"]["minus_NONE"], e["CSR_vs_NONE"]["all"]
    cm_go = t["diff"] >= 0.02 and t["ci95"][0] > 0
    cs_go = rr["diff"] >= 0.05 and rr["ci95"][0] > 0
    any_gain = t["ci95"][0] > 0 or rr["ci95"][0] > 0
    region_ok = g["diff"] >= -0.01
    res["decision"] = "GO" if (cm_go or cs_go) and region_ok else ("WEAK" if any_gain else "STOP")
    for c, ee in out_all.items():
        tl = ee["test"]["minus_LF1"]
        msg = f"{c:5s} lam {ee['lam']}: test cmAP {ee['test']['cmAP']:.4f} (vs LF-1 {tl['diff']:+.4f} {np.round(tl['ci95'], 3).tolist()})"
        if c != "NONE":
            tn, gn, cn = ee["test"]["minus_NONE"], ee["test_region"]["minus_NONE"], ee["CSR_vs_NONE"]["all"]
            msg += (f" | vs NONE: test {tn['diff']:+.4f} {np.round(tn['ci95'], 3).tolist()}, region {gn['diff']:+.4f} "
                    f"{np.round(gn['ci95'], 3).tolist()}, CSR {cn['diff']:+.3f} {np.round(cn['ci95'], 3).tolist()}")
        log(msg)
    log(f"DECISION ({pick[0]}): {res['decision']}")
    np.savez_compressed(out / "pick_scores.npz", S=cands[pick][1].astype(np.float32), window_id=wid)
    for c in combos:                                                      # every candidate at its val-best lam
        lb = pick[1] if c == pick[0] else max(LAMS, key=lambda l: cands[(c, l)][0])
        np.savez_compressed(out / f"scores_{c.replace('+', '_')}.npz", S=cands[(c, lb)][1].astype(np.float32), window_id=wid)
    (out / "metrics.json").write_text(json.dumps(res, indent=2, default=float))
    log("DONE")


if __name__ == "__main__":
    main(*(Path(a) for a in sys.argv[1:6]))
