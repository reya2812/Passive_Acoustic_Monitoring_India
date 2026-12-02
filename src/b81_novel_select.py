"""Doc 57 amendment 2: keep the UNION-F1 crops whole-clip Perch is unsure about (label-free selection).

nov_i = max_s sigmoid(P_crop[i,s]) * (1 - sigmoid(P_clip[w,s])). Selectors keep a fraction f in {0.25, 0.5, 0.75} via a
threshold at the (1-f) quantile over train_fit intervals: NOVEL (novelty), CONF (detector conf), RAND (5 seeds, keep
with prob f). D_all = all intervals. Each set -> per-window max / mean (no crop -> whole clip) -> b47 L1 fit (lam on val).
f for NOVEL and CONF picked on val; RAND compared at NOVEL's f.
Rules: KEEP if test L1(NOVEL_f*) - L1(D_all) >= +0.01, CI lo > 0. SELECTION SIGNAL if mean_s [NOVEL_f* - RAND_f*_s]
>= +0.01 and >= 3 of 5 CIs above 0.

Usage: python b81_novel_select.py <repo> <tdir> <lfdir> <bn_dir> <det_emb_dir> <det_boxes_csv> <calls_csv> <human_emb_dir> <out> fit --job k/n
       python b81_novel_select.py ... report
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
from b77_gain_decomp import match  # noqa: E402

FR, NSEED = [0.25, 0.5, 0.75], 5


def sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(np.nan_to_num(x, nan=-50.0), -50, 50)))


def build(B, Db, csv):
    pos = {w: i for i, w in enumerate(B.wid)}
    dw = np.array([pos[w] for w in Db["wid"]])
    nov = np.zeros(len(dw))
    for a in range(0, len(dw), 20000):
        sl = slice(a, a + 20000)
        nov[sl] = (sig(Db["P"][sl].astype(np.float64)) * (1 - sig(B.P[dw[sl]]))).max(1)
    conf = pd.read_csv(csv, usecols=["box_id", "conf"]).drop_duplicates("box_id").set_index("box_id").conf
    cf = conf.reindex(Db["box"]).to_numpy().astype(float)
    assert not np.isnan(cf).any(), "conf missing for some intervals"
    trw = np.zeros(len(B.wid), bool); trw[B.tr_rows] = True
    tr = trw[dw]
    sets = {"D_all": np.ones(len(dw), bool)}
    for f in FR:
        sets[f"NOVEL_{f}"] = nov >= np.quantile(nov[tr], 1 - f)
        sets[f"CONF_{f}"] = cf >= np.quantile(cf[tr], 1 - f)
        for s in range(NSEED):
            sets[f"RAND_{f}_s{s}"] = np.random.default_rng(L.SEED + 700 + s + int(f * 100)).random(len(dw)) < f
    return dw, nov, sets


def main():
    ap = argparse.ArgumentParser()
    for k in ["repo", "tdir", "lfdir", "bn", "ddir", "dcsv", "calls", "hdir", "out", "mode"]:
        ap.add_argument(k)
    ap.add_argument("--job", default="0/1")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    B = L.Base(Path(a.repo), Path(a.tdir), Path(a.lfdir)); rng = np.random.default_rng(L.SEED)
    Db = load_boxes(a.ddir)
    dw, nov, sets = build(B, Db, a.dcsv)
    if a.mode == "fit":
        k, n = map(int, a.job.split("/"))
        todo = [("NONE", None)] + list(sets.items())
        for i, (nm, sel) in enumerate(todo):
            if i % n != k or (out / f"S_{nm}.npy").exists():
                continue
            if sel is None:
                lam, (v, S, _) = L.best(L.fit(B, []))
            else:
                mx, mn, _ = aggregate(B, dw, Db["P"], sel)
                lam, (v, S, _) = L.best(L.fit(B, [fill(B, mx), fill(B, mn)]))
            np.save(out / f"S_{nm}.npy", S.astype(np.float32))
            print(f"{nm}: lam {lam} val {v:.4f} test {L.cm(B, S, 'test'):.4f} kept {int(sel.sum()) if sel is not None else 0}", flush=True)
        print("FIT DONE", flush=True)
        return
    if a.mode == "l3":  # only for the picked NOVEL f and D_all (run when KEEP)
        f = json.loads((out / "report.json").read_text())["picked_f_NOVEL"]
        bn = list(B.kind(a.bn, "BN", fill="P"))
        for nm in ["D_all", f"NOVEL_{f}"]:
            mx, mn, _ = aggregate(B, dw, Db["P"], sets[nm])
            lam, (v, S, _) = L.best(L.fit(B, [fill(B, mx), fill(B, mn)] + bn))
            np.save(out / f"S3_{nm}.npy", S.astype(np.float32))
            cal = L.calibrate(B, S, np.flatnonzero(B.inf))["test"]
            print(f"L3 {nm}: lam {lam} val {v:.4f} test {L.cm(B, S, 'test'):.4f} region {L.cm(B, S, 'test_region'):.4f} "
                  f"cal {json.dumps(cal, default=float)}", flush=True)
        print("L3 DONE", flush=True)
        return
    # ---------------- report ----------------
    S = {nm: np.load(out / f"S_{nm}.npy").astype(np.float64) for nm in ["NONE"] + list(sets)}
    res = {"sets": {}, "coverage": {}}
    for nm in S:
        r = {"val": L.cm(B, S[nm], "val"), "test": L.cm(B, S[nm], "test"), "region": L.cm(B, S[nm], "test_region")}
        if nm != "NONE":
            r["test_minus_NONE"] = L.diff(B, S["NONE"], S[nm], "test", rng)
        res["sets"][nm] = r
    fN = max(FR, key=lambda f: res["sets"][f"NOVEL_{f}"]["val"])
    fC = max(FR, key=lambda f: res["sets"][f"CONF_{f}"]["val"])
    res["picked_f_NOVEL"], res["picked_f_CONF"] = fN, fC
    nN = f"NOVEL_{fN}"
    d1 = L.diff(B, S["D_all"], S[nN], "test", rng)
    res["rule1_keep"] = {"NOVEL_minus_D_all_test": d1, "region": L.diff(B, S["D_all"], S[nN], "test_region", rng),
                         "val": res["sets"][nN]["val"] - res["sets"]["D_all"]["val"],
                         "decision": "KEEP" if d1["diff"] >= 0.01 and d1["ci95"][0] > 0 else "NOT KEPT"}
    ds = [L.diff(B, S[f"RAND_{fN}_s{s}"], S[nN], "test", rng) for s in range(NSEED)]
    mean = float(np.mean([d["diff"] for d in ds])); above = sum(d["ci95"][0] > 0 for d in ds)
    res["rule2_signal"] = {"mean_test_diff": mean, "per_seed": ds, "n_ci_above_0": above,
                           "mean_region_diff": float(np.mean([L.diff(B, S[f"RAND_{fN}_s{s}"], S[nN], "test_region", rng)["diff"] for s in range(NSEED)])),
                           "mean_val_diff": float(np.mean([res["sets"][nN]["val"] - res["sets"][f"RAND_{fN}_s{s}"]["val"] for s in range(NSEED)])),
                           "decision": "SELECTION SIGNAL" if mean >= 0.01 and above >= 3 else "NOT SHOWN"}
    res["novel_vs_conf"] = {"test": L.diff(B, S[f"CONF_{fC}"], S[nN], "test", rng),
                            "region": L.diff(B, S[f"CONF_{fC}"], S[nN], "test_region", rng)}
    # descriptive coverage on test / Jharkhand, incl. how many found human calls the kept intervals still hit
    Hb = load_boxes(a.hdir)
    hw, dw2, found, tp, best, _ = match(B, Hb, Db)
    assert (dw2 == dw).all()
    for split in ["test", "test_region"]:
        m = B.sp[split][dw]; cv = {}
        for nm in ["D_all"] + [f"{p}_{f}" for p in ["NOVEL", "CONF"] for f in FR] + [f"RAND_{fN}_s0"]:
            g = sets[nm] & m
            hit = np.isin(best, np.flatnonzero(g)) & B.sp[split][hw]
            cv[nm] = {"intervals": int(g.sum()), "windows": len(set(dw[g])), "tp_share": float(tp[g].mean()) if g.any() else None,
                      "human_calls_hit": int(hit.sum()), "novelty_median": float(np.median(nov[g])) if g.any() else None}
        res["coverage"][split] = cv
    (out / "report.json").write_text(json.dumps(res, indent=2, default=float))
    print("set              val     test    region  test-NONE [CI]")
    for nm, r in res["sets"].items():
        if "RAND" in nm and not nm.startswith(f"RAND_{fN}_"):
            continue
        t = r.get("test_minus_NONE", {"diff": 0.0, "ci95": [0, 0]})
        print(f"{nm:16s} {r['val']:.4f}  {r['test']:.4f}  {r['region']:.4f}  {t['diff']:+.4f} {np.round(t['ci95'], 3).tolist()}")
    print("coverage (test):"); [print(f"  {k:16s} {v}") for k, v in res["coverage"]["test"].items()]
    print(f"picked f: NOVEL {fN}, CONF {fC}")
    print("rule1:", json.dumps(res["rule1_keep"], default=float))
    print(f"rule2: mean {mean:+.4f}, CIs above 0: {above}/5 -> {res['rule2_signal']['decision']}")
    print("novel_vs_conf:", json.dumps(res["novel_vs_conf"], default=float))
    print("DECISION:", res["rule1_keep"]["decision"], "|", res["rule2_signal"]["decision"], "REPORT DONE", flush=True)


if __name__ == "__main__":
    main()
