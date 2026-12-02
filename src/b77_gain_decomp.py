"""Doc 57 tests 1-2: why human call timing helps more than detector timing (found vs missed calls, boundaries,
false alarms), from per-box V5 Perch logits (BOX_*.npz files: wid, box, t0, t1 window-relative, P [n, 362]).

Matching per window: human box FOUND if some detector interval has time-IoU >= 0.3 with it; detector interval TP if
it has time-IoU >= 0.3 with some human box. Call sets -> per-window max / mean (no call -> whole-clip Perch) -> b47 L1
fit (lam on val). Each set's score matrix is saved; `report` computes the doc 57 rules.

Usage: python b77_gain_decomp.py <repo> <tdir> <lfdir> <human_box_dir> <det_box_dir> <calls_csv> <out> fit --job k/n
       python b77_gain_decomp.py <repo> <tdir> <lfdir> <human_box_dir> <det_box_dir> <calls_csv> <out> report
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import b64_fitlib as L  # noqa: E402
from b70_degraded_oracle import load_boxes, aggregate, fill  # noqa: E402

NSEED = 5


def tiou(a0, a1, b0, b1):
    inter = np.maximum(0, np.minimum(a1[:, None], b1[None]) - np.maximum(a0[:, None], b0[None]))
    union = np.maximum(a1[:, None], b1[None]) - np.minimum(a0[:, None], b0[None])
    return inter / np.maximum(union, 1e-9)


def match(B, Hb, Db):
    """-> hw, dw (window rows), found [nH] bool, tp [nD] bool, best detector index per found human box (-1)."""
    pos = {w: i for i, w in enumerate(B.wid)}
    hw = np.array([pos[w] for w in Hb["wid"]]); dw = np.array([pos[w] for w in Db["wid"]])
    h0, h1 = np.clip(Hb["t0"], 0, 5), np.clip(Hb["t1"], 0, 5)
    d0, d1 = np.clip(Db["t0"], 0, 5), np.clip(Db["t1"], 0, 5)
    found = np.zeros(len(hw), bool); tp = np.zeros(len(dw), bool); best = np.full(len(hw), -1)
    hi = pd.Series(np.arange(len(hw))).groupby(hw).apply(np.array).to_dict()
    di = pd.Series(np.arange(len(dw))).groupby(dw).apply(np.array).to_dict()
    for w, ih in hi.items():
        idd = di.get(w)
        if idd is None:
            continue
        M = tiou(h0[ih], h1[ih], d0[idd], d1[idd])
        ok = M >= 0.3
        found[ih] = ok.any(1); tp[idd] = ok.any(0)
        b = M.argmax(1); best[ih[ok.any(1)]] = idd[b[ok.any(1)]]
    return hw, dw, found, tp, best, (h0, h1, d0, d1)


def configs(found):
    f = float(found.mean())
    c = [("H_all", None), ("H_found", None), ("H_missed", None), ("D_tp", None), ("D_all", None)]
    c += [(f"R_found_s{s}", f) for s in range(NSEED)] + [(f"R_missed_s{s}", 1 - f) for s in range(NSEED)]
    return c


def main():
    ap = argparse.ArgumentParser()
    for k in ["repo", "tdir", "lfdir", "hdir", "ddir", "calls", "out", "mode"]:
        ap.add_argument(k)
    ap.add_argument("--job", default="0/1")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    B = L.Base(Path(a.repo), Path(a.tdir), Path(a.lfdir)); rng = np.random.default_rng(L.SEED)
    Hb, Db = load_boxes(a.hdir), load_boxes(a.ddir)
    hw, dw, found, tp, best, (h0, h1, d0, d1) = match(B, Hb, Db)
    cfg = configs(found)
    if a.mode == "fit":
        k, n = map(int, a.job.split("/"))
        if k == 0:
            lam0, (_, S0, _) = L.best(L.fit(B, []))
            np.save(out / "S_NONE.npy", S0.astype(np.float32))
        for ci, (nm, p) in enumerate(cfg):
            if ci % n != k or (out / f"S_{nm}.npy").exists():
                continue
            if nm.startswith("D_"):
                wi, P, sel = dw, Db["P"], (tp if nm == "D_tp" else np.ones(len(dw), bool))
            else:
                wi, P = hw, Hb["P"]
                if nm == "H_all":
                    sel = np.ones(len(hw), bool)
                elif nm == "H_found":
                    sel = found
                elif nm == "H_missed":
                    sel = ~found
                else:
                    sel = np.random.default_rng(L.SEED + 100 + ci).random(len(hw)) < p
            mx, mn, _ = aggregate(B, wi, P, sel)
            lam, (v, S, _) = L.best(L.fit(B, [fill(B, mx), fill(B, mn)]))
            np.save(out / f"S_{nm}.npy", S.astype(np.float32))
            (out / f"meta_{nm}.json").write_text(json.dumps({"lam": lam, "val": v, "n_calls": int(sel.sum())}))
            print(f"{nm}: lam {lam} val {v:.4f} test {L.cm(B, S, 'test'):.4f} calls {int(sel.sum())}", flush=True)
        print("FIT DONE", flush=True)
        return
    # ---------------- report ----------------
    S = {nm: np.load(out / f"S_{nm}.npy").astype(np.float64) for nm, _ in [("NONE", 0)] + cfg}
    res = {"found_fraction_all": float(found.mean()), "tp_fraction_all": float(tp.mean()), "sets": {}}
    for split in ["val", "test", "test_region"]:
        m = B.sp[split]
        res[f"found_fraction_{split}"] = float(found[m[hw]].mean()); res[f"tp_fraction_{split}"] = float(tp[m[dw]].mean())
    for nm in S:
        r = {"val": L.cm(B, S[nm], "val"), "test": L.cm(B, S[nm], "test"), "region": L.cm(B, S[nm], "test_region")}
        if nm != "NONE":
            r["test_minus_NONE"] = L.diff(B, S["NONE"], S[nm], "test", rng)
            r["region_minus_NONE"] = L.diff(B, S["NONE"], S[nm], "test_region", rng)
        res["sets"][nm] = r

    def seeds_rule(a_nm, pref):
        ds = [L.diff(B, S[f"{pref}_s{s}"], S[a_nm], "test", rng) for s in range(NSEED)]
        mean = float(np.mean([d["diff"] for d in ds]))
        below = sum(d["ci95"][1] < 0 for d in ds); above = sum(d["ci95"][0] > 0 for d in ds)
        reg = float(np.mean([L.diff(B, S[f"{pref}_s{s}"], S[a_nm], "test_region", rng)["diff"] for s in range(NSEED)]))
        val = float(np.mean([L.cm(B, S[a_nm], "val") - L.cm(B, S[f"{pref}_s{s}"], "val") for s in range(NSEED)]))
        dec = "WRONG CALLS" if mean <= -0.01 and below >= 3 else ("RIGHT CALLS" if mean >= 0.01 and above >= 3 else "NO DIFFERENCE")
        return {"mean_test_diff": mean, "per_seed": ds, "n_ci_below_0": below, "n_ci_above_0": above,
                "mean_region_diff": reg, "mean_val_diff": val, "decision": dec}

    res["test1_found_vs_random"] = seeds_rule("H_found", "R_found")
    res["test1_missed_vs_random"] = seeds_rule("H_missed", "R_missed")
    d2 = L.diff(B, S["D_tp"], S["H_found"], "test", rng)
    res["test2_boundaries"] = {"H_found_minus_D_tp_test": d2,
                               "region": L.diff(B, S["D_tp"], S["H_found"], "test_region", rng),
                               "val": L.cm(B, S["H_found"], "val") - L.cm(B, S["D_tp"], "val"),
                               "decision": "BOUNDARIES HURT" if d2["diff"] >= 0.01 and d2["ci95"][0] > 0 else "NOT SHOWN"}
    dc = L.diff(B, S["D_all"], S["D_tp"], "test", rng)
    res["false_alarms"] = {"D_tp_minus_D_all_test": dc, "region": L.diff(B, S["D_all"], S["D_tp"], "test_region", rng),
                           "decision": "FALSE ALARMS HURT" if dc["diff"] >= 0.01 and dc["ci95"][0] > 0 else "NOT SHOWN"}
    # descriptives: found vs missed human boxes, test + Jharkhand
    C = pd.read_csv(a.calls, usecols=["box_id", "species_key", "taxon_class", "duration_s"]).drop_duplicates("box_id").set_index("box_id")
    colof = {k: i for i, k in enumerate(B.vocab["species_key"])}
    sk = C.species_key.reindex(Hb["box"]).to_numpy()
    col = np.array([colof.get(k, -1) if k == k else -1 for k in sk])
    ok = col >= 0
    own_call = np.full(len(hw), np.nan); own_clip = np.full(len(hw), np.nan)
    own_call[ok] = Hb["P"][ok, col[ok]].astype(float); own_clip[ok] = B.P[hw[ok], col[ok]]
    ov = np.zeros(len(hw))
    for w, ih in pd.Series(np.arange(len(hw))).groupby(hw).apply(np.array).items():
        M = tiou(h0[ih], h1[ih], h0[ih], h1[ih]) > 0
        ov[ih] = M.sum(1) - 1
    dur = h1 - h0; tax = C.taxon_class.reindex(Hb["box"]).to_numpy()
    desc = {}
    for split in ["test", "test_region"]:
        m = B.sp[split][hw]
        dd = {}
        for nm, g in [("found", m & found), ("missed", m & ~found)]:
            add = own_call[g] - own_clip[g]
            dd[nm] = {"n": int(g.sum()), "duration_median_s": float(np.median(dur[g])) if g.any() else None,
                      "short_lt_0.3s_share": float((dur[g] < 0.3).mean()) if g.any() else None,
                      "overlapping_share": float((ov[g] > 0).mean()) if g.any() else None,
                      "own_species_clip_logit_median": float(np.nanmedian(own_clip[g])) if g.any() else None,
                      "added_evidence_median": float(np.nanmedian(add)) if g.any() else None,
                      "added_evidence_mean": float(np.nanmean(add)) if g.any() else None,
                      "added_evidence_gt_1_share": float(np.nanmean(add > 1)) if g.any() else None,
                      "taxa": pd.Series(tax[g]).value_counts(normalize=True).round(3).to_dict()}
        g = m & found & (best >= 0)
        e0 = d0[best[g]] - h0[g]; e1 = d1[best[g]] - h1[g]
        dd["boundary_error_s"] = {"start_median": float(np.median(e0)), "start_abs_median": float(np.median(np.abs(e0))),
                                  "end_median": float(np.median(e1)), "end_abs_median": float(np.median(np.abs(e1))),
                                  "det_len_over_human_len_median": float(np.median((d1[best[g]] - d0[best[g]]) / np.maximum(h1[g] - h0[g], 0.01)))}
        desc[split] = dd
    res["descriptive"] = desc
    (out / "report.json").write_text(json.dumps(res, indent=2, default=float))
    s = res["sets"]
    print("set           val     test    region   test-NONE [CI]")
    for nm in ["NONE", "H_all", "H_found", "H_missed", "D_tp", "D_all"] + [c for c, _ in cfg if c.startswith("R_")]:
        r = s[nm]; t = r.get("test_minus_NONE", {"diff": 0, "ci95": [0, 0]})
        print(f"{nm:13s} {r['val']:.4f}  {r['test']:.4f}  {r['region']:.4f}  {t['diff']:+.4f} {np.round(t['ci95'], 3).tolist()}")
    for k in ["test1_found_vs_random", "test1_missed_vs_random"]:
        r = res[k]; print(k, f"mean test diff {r['mean_test_diff']:+.4f}, CIs below 0: {r['n_ci_below_0']}/5, above: {r['n_ci_above_0']}/5, "
                             f"region {r['mean_region_diff']:+.4f}, val {r['mean_val_diff']:+.4f} -> {r['decision']}")
    print("test2", json.dumps(res["test2_boundaries"], default=float))
    print("false alarms", json.dumps(res["false_alarms"], default=float))
    print("descriptive", json.dumps(desc, indent=1, default=float))
    print("REPORT DONE", flush=True)


if __name__ == "__main__":
    main()
