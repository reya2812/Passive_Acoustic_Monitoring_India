"""Doc 57 amendment 1: do coverage (which windows) and spread explain the found / missed result?

Detector windows = windows with >= 1 FOUND human call (b77 matching). Sets (human calls only, b77 aggregation + b47
L1 fit): H_detwin (all human calls in detector windows), H_otherwin (all human calls elsewhere), R_spread_s0..4 (same
count as H_found; windows in random order, one random call per window per round). R_found_s* and NONE are read from
the b77 output dir (same seeds as test 1).
Check A: WINDOWS MATTER if test(H_otherwin) - test(H_detwin) >= +0.01 with CI lo > 0.
Check B: SPREAD HELPS if mean_s [test(R_spread_s) - test(R_found_s)] >= +0.01 and >= 3 of 5 CIs above 0.

Usage: python b80_coverage_checks.py <repo> <tdir> <lfdir> <human_box_dir> <det_box_dir> <calls_csv> <b77_out> <out> fit --job k/n
       python b80_coverage_checks.py ... report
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
from b77_gain_decomp import match, NSEED  # noqa: E402


def spread(hw, n_target, seed):
    rng = np.random.default_rng(seed)
    by_w = pd.Series(np.arange(len(hw))).groupby(hw).apply(lambda s: list(rng.permutation(s.to_numpy()))).to_dict()
    order = rng.permutation(np.array(list(by_w)))
    sel = np.zeros(len(hw), bool); got = 0
    while got < n_target:
        took = False
        for w in order:
            if by_w[w]:
                sel[by_w[w].pop()] = True; got += 1; took = True
                if got >= n_target:
                    break
        if not took:
            break
    return sel


def main():
    ap = argparse.ArgumentParser()
    for k in ["repo", "tdir", "lfdir", "hdir", "ddir", "calls", "b77", "out", "mode"]:
        ap.add_argument(k)
    ap.add_argument("--job", default="0/1")
    a = ap.parse_args()
    out, b77 = Path(a.out), Path(a.b77); out.mkdir(parents=True, exist_ok=True)
    B = L.Base(Path(a.repo), Path(a.tdir), Path(a.lfdir)); rng = np.random.default_rng(L.SEED)
    Hb, Db = load_boxes(a.hdir), load_boxes(a.ddir)
    hw, dw, found, tp, best, _ = match(B, Hb, Db)
    detwin = np.zeros(len(B.wid), bool); detwin[hw[found]] = True
    sets = {"H_detwin": detwin[hw], "H_otherwin": ~detwin[hw]}
    for s in range(NSEED):
        sets[f"R_spread_s{s}"] = spread(hw, int(found.sum()), L.SEED + 500 + s)
    if a.mode == "fit":
        k, n = map(int, a.job.split("/"))
        for i, (nm, sel) in enumerate(sets.items()):
            if i % n != k or (out / f"S_{nm}.npy").exists():
                continue
            mx, mn, _ = aggregate(B, hw, Hb["P"], sel)
            lam, (v, S, _) = L.best(L.fit(B, [fill(B, mx), fill(B, mn)]))
            np.save(out / f"S_{nm}.npy", S.astype(np.float32))
            print(f"{nm}: lam {lam} val {v:.4f} test {L.cm(B, S, 'test'):.4f} calls {int(sel.sum())}", flush=True)
        print("FIT DONE", flush=True)
        return
    S = {nm: np.load(out / f"S_{nm}.npy").astype(np.float64) for nm in sets}
    for nm in ["NONE", "H_found", "H_missed", "H_all"] + [f"R_found_s{s}" for s in range(NSEED)]:
        S[nm] = np.load(b77 / f"S_{nm}.npy").astype(np.float64)
    C = pd.read_csv(a.calls, usecols=["box_id", "species_key"]).drop_duplicates("box_id").set_index("box_id")
    sk = C.species_key.reindex(Hb["box"]).to_numpy()
    allsets = {**sets, "H_found": found, "H_missed": ~found, "H_all": np.ones(len(hw), bool)}
    for s in range(NSEED):
        allsets[f"R_found_s{s}"] = np.random.default_rng(L.SEED + 100 + 5 + s).random(len(hw)) < found.mean()
    res = {"coverage": {}, "sets": {}}
    for split in ["test", "test_region"]:
        m = B.sp[split][hw]; cv = {}
        for nm, sel in allsets.items():
            g = sel & m
            cv[nm] = {"calls": int(g.sum()), "windows": len(set(hw[g])), "window_species": len(set(zip(hw[g], sk[g]))),
                      "recordings": len(set(B.files[hw[g]]))}
        res["coverage"][split] = cv
    for nm in S:
        r = {"val": L.cm(B, S[nm], "val"), "test": L.cm(B, S[nm], "test"), "region": L.cm(B, S[nm], "test_region")}
        if nm != "NONE":
            r["test_minus_NONE"] = L.diff(B, S["NONE"], S[nm], "test", rng)
        res["sets"][nm] = r
    dA = L.diff(B, S["H_detwin"], S["H_otherwin"], "test", rng)
    res["checkA"] = {"otherwin_minus_detwin_test": dA, "region": L.diff(B, S["H_detwin"], S["H_otherwin"], "test_region", rng),
                     "val": res["sets"]["H_otherwin"]["val"] - res["sets"]["H_detwin"]["val"],
                     "decision": "WINDOWS MATTER" if dA["diff"] >= 0.01 and dA["ci95"][0] > 0 else "NOT SHOWN"}
    ds = [L.diff(B, S[f"R_found_s{s}"], S[f"R_spread_s{s}"], "test", rng) for s in range(NSEED)]
    mean = float(np.mean([d["diff"] for d in ds])); above = sum(d["ci95"][0] > 0 for d in ds)
    res["checkB"] = {"mean_test_diff": mean, "per_seed": ds, "n_ci_above_0": above,
                     "mean_region_diff": float(np.mean([L.diff(B, S[f"R_found_s{s}"], S[f"R_spread_s{s}"], "test_region", rng)["diff"] for s in range(NSEED)])),
                     "mean_val_diff": float(np.mean([L.cm(B, S[f"R_spread_s{s}"], "val") - L.cm(B, S[f"R_found_s{s}"], "val") for s in range(NSEED)])),
                     "decision": "SPREAD HELPS" if mean >= 0.01 and above >= 3 else "NOT SHOWN"}
    (out / "report.json").write_text(json.dumps(res, indent=2, default=float))
    print("set            val     test    region  test-NONE [CI]")
    for nm, r in res["sets"].items():
        t = r.get("test_minus_NONE", {"diff": 0.0, "ci95": [0, 0]})
        print(f"{nm:14s} {r['val']:.4f}  {r['test']:.4f}  {r['region']:.4f}  {t['diff']:+.4f} {np.round(t['ci95'], 3).tolist()}")
    print("coverage (test):"); [print(f"  {k:14s} {v}") for k, v in res["coverage"]["test"].items()]
    print("checkA:", json.dumps({k: v for k, v in res["checkA"].items()}, default=float))
    print(f"checkB: mean {mean:+.4f}, CIs above 0: {above}/5, region {res['checkB']['mean_region_diff']:+.4f}, "
          f"val {res['checkB']['mean_val_diff']:+.4f} -> {res['checkB']['decision']}")
    print("REPORT DONE", flush=True)


if __name__ == "__main__":
    main()
