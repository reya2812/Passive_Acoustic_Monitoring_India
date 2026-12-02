"""Doc 28: S1 (val gate) and S2 (test, once) for species-conditioned views.

Track A: P* = max(P_full, P_view) for each window's K candidates, inside LF-1 (weights unchanged). SC = primary
(time + frequency), SB = frequency only. Secondary: the same P* inside SE-NONE (doc 27's refit control, refit here
deterministically, lam = 0.1 as picked there on val).
Guards (system threshold p >= 0.3 with LF-1's hierarchical Platt unchanged): micro-F1, empty-window false-alarm rate.

Usage: python b45_species_views_eval.py s1|s2 <scores_dir> <out_dir> [--partial]
  --partial: allow missing view scores (smoke tests only; missing windows keep P_full).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import b12_team_baselines as b12  # noqa: E402
import b42_split_ensemble as b42  # noqa: E402
from b16_fusion import TAXA4  # noqa: E402
from b41_split_scores import window_subset  # noqa: E402
from b44_species_views import ROOT, REPO, LFDIR, TDIR, species_boxes  # noqa: E402

SEED = 1404
TH = np.log(0.3 / 0.7)


def load_views(sdir, wid, nsp):
    pos = {w: i for i, w in enumerate(wid)}
    V = {k: np.full((len(wid), nsp), np.nan, np.float64) for k in ("SC", "SB")}
    seg = {}
    for f in sorted(sdir.glob("*_shard*_part*.npz")):
        z = np.load(f)
        r = np.array([pos[i] for i in z["ids"]])
        for k in V:
            V[k][r[:, None], z["cand"]] = z[k]
        for i, rr in enumerate(r):
            seg[rr] = (z["cand"][i], z["seg"][i])
    return V, seg


def se_none(P, Htr, Y, tr_rows, fcols, pocols, tax4, lam=0.1):
    """Refit doc 27's SE-NONE control: returns (Wt per fused species, taxon priors)."""
    Ytr = Y[tr_rows][:, fcols].astype(np.float64); WT = b42.bal_w(Ytr)
    tf = tax4[fcols]
    F_list = [np.nan_to_num(P, nan=0.0), np.nan_to_num(Htr, nan=0.0)]
    Ztr = b42.feats([a[:, fcols] for a in F_list], tr_rows)
    pri = {}
    for t in np.unique(tf):
        m = tf == t
        pri[t] = b42.fit_w(Ztr[:, m].reshape(-1, Ztr.shape[2]), Ytr[:, m].ravel(), (WT[:, m] / m.sum()).ravel())
    Wt = np.zeros((len(fcols), Ztr.shape[2]))
    for jj in range(len(fcols)):
        p_ = pri[tf[jj]]
        Wt[jj] = b42.fit_w(Ztr[:, jj], Ytr[:, jj], WT[:, jj], prior=p_, lam=lam, x0=p_.copy())
    return Wt, pri


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage"); ap.add_argument("sdir"); ap.add_argument("out"); ap.add_argument("--partial", action="store_true")
    a = ap.parse_args()
    sdir, out = Path(a.sdir), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    logf = open(out / f"{a.stage}.log", "a")

    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()
    W, Y, vocab = b12.load_windows(REPO)
    wid = W["window_id"].to_numpy().astype(str)
    zt, zl = np.load(TDIR / "scores.npz"), np.load(LFDIR / "scores.npz")
    P, H, LF = zt["Perch_logits"].astype(np.float64), zt["A"].astype(np.float64), zl["LF1"].astype(np.float64)
    prm = np.load(LFDIR / "params.npz"); A1, fcols = prm["LF1"], prm["fcols"]
    pl = np.load(ROOT / "results/calibration_lf1/platt_Fusion_A.npz"); alpha, beta = pl["alpha"], pl["b"]
    sp = {s: (W.split == s).to_numpy() for s in b12.SPLITS}
    has_p = ~np.isnan(P).all(0); seen = Y[sp["train"]].sum(0) > 0; inf = has_p | seen
    taxon = vocab["taxon_class"].to_numpy(); tax4 = np.where(np.isin(taxon, TAXA4[:3]), taxon, "other")
    pocols = np.flatnonzero(has_p & ~seen)
    files = W["file"].to_numpy()
    tri = np.flatnonzero(sp["train"])
    sub = np.zeros(len(W), bool); sub[window_subset(W).index] = True
    tr_rows = np.flatnonzero(sp["train"] & sub)
    Htr = H.copy(); Htr[tri] = np.load(LFDIR / "H_oof_train.npy")

    splits = ["val"] if a.stage == "s1" else ["test", "test_region"]
    ev = np.isin(W.split.to_numpy(), splits)
    V, seg = load_views(sdir, wid, len(vocab))
    cov = (~np.isnan(V["SC"][ev])).any(1).mean()
    if a.stage == "s2":   # CSR percentiles are taken against each model's own val scores, so val views are needed too
        vcov = (~np.isnan(V["SC"][sp["val"]])).any(1).mean()
        log(f"s2: val view coverage (for CSR reference): {vcov:.4f}")
        if vcov < 0.999 and not a.partial:
            raise SystemExit("val view scores missing; CSR reference would be wrong")
        ev = ev | sp["val"]
    log(f"{a.stage}: view coverage on {splits}: {cov:.4f}")
    if cov < 0.999 and not a.partial:
        raise SystemExit("incomplete view scores; refusing to evaluate (use --partial only for smoke tests)")

    def lf1(Ps):
        S = LF.copy()
        S[:, fcols] = A1[0] * Ps[:, fcols] + A1[1] * H[:, fcols] + A1[2]
        S[:, pocols] = Ps[:, pocols]
        S[~ev] = LF[~ev]
        return S
    Wt, pri = se_none(P, Htr, Y, tr_rows, fcols, pocols, tax4)

    def sen(Ps):
        S = LF.copy(); rows = np.flatnonzero(ev)
        Z = b42.feats([np.nan_to_num(Ps, nan=0.0)[:, fcols], np.nan_to_num(H, nan=0.0)[:, fcols]], rows)
        S[rows[:, None], fcols[None, :]] = (Z * Wt[None]).sum(-1)
        for j in pocols:
            p_ = pri.get(tax4[j])
            if p_ is not None:
                S[rows, j] = np.nan_to_num(Ps[rows, j], nan=0.0) * p_[0] + p_[-1]
        return S
    star = {k: np.where(np.isnan(V[k]), P, np.fmax(P, V[k])) for k in V}
    models = {"LF1": LF, "SC": lf1(star["SC"]), "SB": lf1(star["SB"]),
              "SE_NONE": sen(P), "SE_NONE+SC": sen(star["SC"])}

    rng = np.random.default_rng(SEED)
    evrows = np.flatnonzero(np.isin(W.split.to_numpy(), splits))
    multi = evrows[Y[evrows][:, inf].sum(1) >= 2]
    ot = W["overlap_type"].to_numpy()[multi]
    csr = {n: b42.csr(S, Y, inf, multi, S[sp["val"]]) for n, S in models.items()}

    def csr_cmp(n, base):
        o = {"all": b42.boot_mean_diff(csr[n], csr[base], files[multi], rng)}
        for t in ["none", "time_only", "time_freq"]:
            m = ot == t
            if m.sum() > 5:
                o[t] = b42.boot_mean_diff(csr[n][m], csr[base][m], files[multi][m], rng)
        return o

    def det(S, m):
        Z = S[m] * np.exp(alpha) + beta
        D = (Z >= TH) & inf[None]
        y = Y[m] == 1
        tp, fp, fn = (D & y).sum(), (D & ~y).sum(), (~D & y).sum()
        empty = Y[m].sum(1) == 0
        return {"micro_F1": float(2 * tp / (2 * tp + fp + fn)), "precision": float(tp / max(tp + fp, 1)),
                "recall": float(tp / max(tp + fn, 1)), "empty_false_alarm": float(D[empty].any(1).mean())}

    res = {"stage": a.stage, "splits": splits, "coverage": float(cov), "models": {}}
    for n, S in models.items():
        r = {}
        for s in splits:
            m = sp[s]
            # detection guard uses LF-1's Platt calibration, valid only for models on LF-1's scale (not SE-NONE refits)
            dd = det(S, m) if not n.startswith("SE_") else {"micro_F1": None, "precision": None, "recall": None,
                                                             "empty_false_alarm": None}
            r[s] = {"cmAP": b12.cmap(S[m], Y[m])[0], **dd,
                    **{f"cmAP_{t}": b12.cmap(S[m], Y[m], np.flatnonzero(tax4 == t))[0] for t in TAXA4[:3]}}
            for base in (["LF1"] + (["SE_NONE"] if n == "SE_NONE+SC" else [])):
                if n != base:
                    bt = b12.bootstrap(models[base][m], S[m], Y[m], files[m], rng)
                    r[s][f"minus_{base}"] = {"diff": r[s]["cmAP"] - b12.cmap(models[base][m], Y[m])[0],
                                             "ci95": bt["B_minus_A_ci95"]}
        if n != "LF1":
            r["CSR_vs_LF1"] = csr_cmp(n, "LF1")
        res["models"][n] = r
    res["models"]["SE_NONE+SC"]["CSR_vs_SE_NONE"] = csr_cmp("SE_NONE+SC", "SE_NONE")
    res["models"]["SC"]["CSR_vs_SB"] = csr_cmp("SC", "SB")

    # false-alarm diagnostic: how much the view raises present vs absent candidates (eval rows with views)
    for k in ("SC", "SB"):
        m = np.isin(W.split.to_numpy(), splits)[:, None] & ~np.isnan(V[k])
        gain = np.fmax(V[k] - P, 0)[m]; yy = Y[m] == 1
        res[f"{k}_gain_present_vs_absent"] = {"present_mean_gain": float(gain[yy].mean()) if yy.any() else None,
                                             "absent_mean_gain": float(gain[~yy].mean()),
                                             "present_raised_share": float((gain[yy] > 0).mean()) if yy.any() else None,
                                             "absent_raised_share": float((gain[~yy] > 0).mean())}
    # localisation: present candidates with a box in the window
    SBX = species_boxes(vocab); hits = []
    for r_, (cand, sg) in seg.items():
        if W.split.iat[r_] not in splits:
            continue
        st = W.start_s.iat[r_]
        for j, (a0, a1) in zip(cand, sg):
            bx = SBX.get((files[r_], int(j)))
            if Y[r_, j] == 1 and bx is not None:
                rel = bx[(bx[:, 0] < st + 5) & (bx[:, 1] > st)] - st
                if len(rel):
                    hits.append(bool(((rel[:, 0] < a1) & (rel[:, 1] > a0)).any()))
    res["localisation_hit_rate"] = {"n": len(hits), "hit": float(np.mean(hits)) if hits else None}

    # ---------------- decisions
    sc, base = res["models"]["SC"], res["models"]["LF1"]
    if a.stage == "s1":
        c = sc["CSR_vs_LF1"]["all"]; v = sc["val"]
        guards = {"micro_F1": v["micro_F1"] - base["val"]["micro_F1"] >= -0.01,
                  "empty_false_alarm": v["empty_false_alarm"] - base["val"]["empty_false_alarm"] <= 0.02}
        res["S1_GO"] = bool(c["diff"] >= 0.02 and c["ci95"][0] > 0 and v["cmAP"] - base["val"]["cmAP"] >= -0.01
                            and all(guards.values()))
        res["S1_guards"] = guards
        log(f"S1 SC: val cmAP {v['cmAP']:.4f} (LF-1 {base['val']['cmAP']:.4f}), CSR {c['diff']:+.3f} "
            f"{np.round(c['ci95'], 3).tolist()}, F1 {v['micro_F1']:.3f} (LF-1 {base['val']['micro_F1']:.3f}), "
            f"empty FA {v['empty_false_alarm']:.3f} (LF-1 {base['val']['empty_false_alarm']:.3f}) -> "
            f"{'GO to test' if res['S1_GO'] else 'STOP'}")
    else:
        c = sc["CSR_vs_LF1"]["all"]; t, g = sc["test"], sc["test_region"]
        guards = {s: {"micro_F1": sc[s]["micro_F1"] - base[s]["micro_F1"] >= -0.01,
                      "empty_false_alarm": sc[s]["empty_false_alarm"] - base[s]["empty_false_alarm"] <= 0.02}
                  for s in splits}
        res["S2_PASS"] = bool(c["diff"] >= 0.02 and c["ci95"][0] > 0 and t["minus_LF1"]["diff"] >= -0.01
                              and g["minus_LF1"]["diff"] >= -0.01 and g["minus_LF1"]["ci95"][0] >= -0.02
                              and all(all(x.values()) for x in guards.values()))
        res["S2_guards"] = guards
        sn = res["models"]["SE_NONE+SC"]; cn = sn["CSR_vs_SE_NONE"]["all"]
        res["adds_to_refit"] = bool(cn["diff"] >= 0.02 and cn["ci95"][0] > 0 and sn["test"]["minus_SE_NONE"]["diff"] >= -0.01)
        cb = sc["CSR_vs_SB"]["all"]
        res["time_localisation_matters"] = bool(cb["ci95"][0] > 0)
        log(f"S2 SC: test {t['minus_LF1']['diff']:+.4f} {np.round(t['minus_LF1']['ci95'], 3).tolist()}, region "
            f"{g['minus_LF1']['diff']:+.4f} {np.round(g['minus_LF1']['ci95'], 3).tolist()}, CSR {c['diff']:+.3f} "
            f"{np.round(c['ci95'], 3).tolist()} -> {'PASS' if res['S2_PASS'] else 'FAIL'}; adds to refit "
            f"{res['adds_to_refit']}; time localisation matters {res['time_localisation_matters']}")
    for n, r in res["models"].items():
        s0 = splits[0]
        dt = (f" F1 {r[s0]['micro_F1']:.3f} P {r[s0]['precision']:.3f} R {r[s0]['recall']:.3f} "
              f"emptyFA {r[s0]['empty_false_alarm']:.3f}") if r[s0]["micro_F1"] is not None else " (no detection metrics: own scale)"
        log(f"  {n:11s} {s0} cmAP {r[s0]['cmAP']:.4f}{dt}"
            + (f" CSR {r['CSR_vs_LF1']['all']['diff']:+.3f}" if "CSR_vs_LF1" in r else ""))
    log(f"  gain diag SC {res['SC_gain_present_vs_absent']}; localisation {res['localisation_hit_rate']}")
    (out / f"{a.stage}.json").write_text(json.dumps(res, indent=2, default=float))


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    main()
