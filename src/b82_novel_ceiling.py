"""Doc 57 amendment 3: are the human calls whole-clip Perch is unsure about worth finding? (ceiling at today's budget)

nov_i = max_s sigmoid(P_crop[i,s]) * (1 - sigmoid(P_clip[w,s])) (label-free, as b81). f = fraction of human calls
UNION-F1 found (all splits). H_NOVEL: nov >= (1-f) quantile over train_fit human calls. H_ANTI: lowest nov, same f.
H_UNSURE (uses labels, descriptive): lowest own-species clip logit, same f. H_found / R_found_s* / NONE reused from b77.
Rule: WORTH A DETECTOR if mean_s [H_NOVEL - R_found_s] >= +0.01 and >= 3 of 5 CIs above 0.

Usage: python b82_novel_ceiling.py <repo> <tdir> <lfdir> <human_emb> <det_emb> <calls_csv> <b77_out> <out> fit|report
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import b64_fitlib as L  # noqa: E402
from b70_degraded_oracle import load_boxes, aggregate, fill  # noqa: E402
from b77_gain_decomp import match, NSEED  # noqa: E402
from b81_novel_select import sig  # noqa: E402


def main():
    repo, tdir, lfdir, hdir, ddir, calls, b77, out, mode = sys.argv[1:10]
    out, b77 = Path(out), Path(b77); out.mkdir(parents=True, exist_ok=True)
    B = L.Base(Path(repo), Path(tdir), Path(lfdir)); rng = np.random.default_rng(L.SEED)
    Hb, Db = load_boxes(hdir), load_boxes(ddir)
    hw, dw, found, tp, best, _ = match(B, Hb, Db)
    f = float(found.mean())
    nov = np.zeros(len(hw))
    for a in range(0, len(hw), 20000):
        sl = slice(a, a + 20000)
        nov[sl] = (sig(Hb["P"][sl].astype(np.float64)) * (1 - sig(B.P[hw[sl]]))).max(1)
    C = pd.read_csv(calls, usecols=["box_id", "species_key"]).drop_duplicates("box_id").set_index("box_id")
    colof = {k: i for i, k in enumerate(B.vocab["species_key"])}
    col = np.array([colof.get(k, -1) if k == k else -1 for k in C.species_key.reindex(Hb["box"]).to_numpy()])
    own = np.full(len(hw), np.inf); ok = col >= 0
    own[ok] = np.nan_to_num(B.P[hw[ok], col[ok]], nan=np.inf)
    trw = np.zeros(len(B.wid), bool); trw[B.tr_rows] = True; tr = trw[hw]
    sets = {"H_NOVEL": nov >= np.quantile(nov[tr], 1 - f),
            "H_ANTI": nov <= np.quantile(nov[tr], f),
            "H_UNSURE": own <= np.quantile(own[tr & ok], f)}
    if mode == "fit":
        for nm, sel in sets.items():
            if (out / f"S_{nm}.npy").exists():
                continue
            mx, mn, _ = aggregate(B, hw, Hb["P"], sel)
            lam, (v, S, _) = L.best(L.fit(B, [fill(B, mx), fill(B, mn)]))
            np.save(out / f"S_{nm}.npy", S.astype(np.float32))
            print(f"{nm}: lam {lam} val {v:.4f} test {L.cm(B, S, 'test'):.4f} calls {int(sel.sum())}", flush=True)
        print("FIT DONE", flush=True)
        return
    S = {nm: np.load(out / f"S_{nm}.npy").astype(np.float64) for nm in sets}
    for nm in ["NONE", "H_found", "H_all"] + [f"R_found_s{s}" for s in range(NSEED)]:
        S[nm] = np.load(b77 / f"S_{nm}.npy").astype(np.float64)
    allsets = {**sets, "H_found": found, "H_all": np.ones(len(hw), bool)}
    for s in range(NSEED):  # same draws as b77 (config index 5 + s)
        allsets[f"R_found_s{s}"] = np.random.default_rng(L.SEED + 100 + 5 + s).random(len(hw)) < f
    res = {"found_fraction": f, "sets": {}, "coverage": {}}
    for split in ["test", "test_region"]:
        m = B.sp[split][hw]; cv = {}
        for nm, sel in allsets.items():
            g = sel & m
            cv[nm] = {"calls": int(g.sum()), "windows": len(set(hw[g])), "window_species": len(set(zip(hw[g], col[g]))),
                      "recordings": len(set(B.files[hw[g]])), "found_share": float(found[g].mean()) if g.any() else None}
        res["coverage"][split] = cv
    for nm in S:
        r = {"val": L.cm(B, S[nm], "val"), "test": L.cm(B, S[nm], "test"), "region": L.cm(B, S[nm], "test_region")}
        if nm != "NONE":
            r["test_minus_NONE"] = L.diff(B, S["NONE"], S[nm], "test", rng)
        res["sets"][nm] = r
    ds = [L.diff(B, S[f"R_found_s{s}"], S["H_NOVEL"], "test", rng) for s in range(NSEED)]
    mean = float(np.mean([d["diff"] for d in ds])); above = sum(d["ci95"][0] > 0 for d in ds)
    res["rule"] = {"mean_test_diff": mean, "per_seed": ds, "n_ci_above_0": above,
                   "mean_region_diff": float(np.mean([L.diff(B, S[f"R_found_s{s}"], S["H_NOVEL"], "test_region", rng)["diff"] for s in range(NSEED)])),
                   "mean_val_diff": float(np.mean([res["sets"]["H_NOVEL"]["val"] - res["sets"][f"R_found_s{s}"]["val"] for s in range(NSEED)])),
                   "decision": "WORTH A DETECTOR" if mean >= 0.01 and above >= 3 else "NOT SHOWN"}
    res["novel_minus_found"] = {"test": L.diff(B, S["H_found"], S["H_NOVEL"], "test", rng),
                                "region": L.diff(B, S["H_found"], S["H_NOVEL"], "test_region", rng)}
    (out / "report.json").write_text(json.dumps(res, indent=2, default=float))
    print(f"found fraction {f:.3f}")
    print("set            val     test    region  test-NONE [CI]")
    for nm, r in res["sets"].items():
        t = r.get("test_minus_NONE", {"diff": 0.0, "ci95": [0, 0]})
        print(f"{nm:14s} {r['val']:.4f}  {r['test']:.4f}  {r['region']:.4f}  {t['diff']:+.4f} {np.round(t['ci95'], 3).tolist()}")
    print("coverage (test):"); [print(f"  {k:14s} {v}") for k, v in res["coverage"]["test"].items()]
    print("coverage (Jharkhand):"); [print(f"  {k:14s} {v}") for k, v in res["coverage"]["test_region"].items()]
    print(f"rule: mean {mean:+.4f}, CIs above 0 {above}/5, region {res['rule']['mean_region_diff']:+.4f}, "
          f"val {res['rule']['mean_val_diff']:+.4f} -> {res['rule']['decision']}")
    print("novel_minus_found:", json.dumps(res["novel_minus_found"], default=float))
    print("REPORT DONE", flush=True)


if __name__ == "__main__":
    main()
