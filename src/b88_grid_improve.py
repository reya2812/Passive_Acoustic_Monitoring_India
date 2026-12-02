"""Doc 57 amendment 7: (a) multi-scale grid G1 + G2; (b) linear call head trained on G1 grid crops (+ human crops).

Rules (test, B.inf species, bootstrap 500 seed 1404): KEEP if L3_X - L3_G1 >= +0.01 with CI lo > 0, X in {G12, G1+T}.
Final model: a candidate replaces L3_G1 only if it passed its rule and has higher val (highest val if both).

Usage: python b88_grid_improve.py <repo> <tdir> <lfdir> <bn_dir> <emb_G1> <emb_G2> <emb_human> <calls_csv> <out>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).parent))
import b64_fitlib as L  # noqa: E402
from b70_degraded_oracle import aggregate, fill  # noqa: E402
from b79_call_head import load, train_head, SEED, NOCROP  # noqa: E402


def covers(c0, c1, h0, h1):
    ov = np.clip(np.minimum(c1[:, None], h1[None]) - np.maximum(c0[:, None], h0[None]), 0, None)
    un = (c1 - c0)[:, None] + (h1 - h0)[None] - ov
    return (ov / np.maximum(un, 1e-9) >= 0.3) | (ov / np.maximum((h1 - h0)[None], 1e-9) >= 0.5)


def main():
    repo, tdir, lfdir, bdir, g1d, g2d, hdir, calls, out = sys.argv[1:10]
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(16)
    B = L.Base(Path(repo), Path(tdir), Path(lfdir)); Cc = np.flatnonzero(B.inf)
    pos = {w: i for i, w in enumerate(B.wid)}; C = B.P.shape[1]
    G1, G2, H = load(g1d), load(g2d), load(hdir)
    gw = np.array([pos[w] for w in G1["wid"]]); g2w = np.array([pos[w] for w in G2["wid"]]); hw = np.array([pos[w] for w in H["wid"]])

    def feats(wi, P):
        mx, mn, _ = aggregate(B, wi, P, np.ones(len(wi), bool)); return [fill(B, mx), fill(B, mn)]
    F1, F2 = feats(gw, G1["P"]), feats(g2w, G2["P"])
    bn = list(B.kind(bdir, "BN", fill="P"))
    # labels
    cl = pd.read_csv(calls, usecols=["box_id", "species_key"]).drop_duplicates("box_id").set_index("box_id").species_key
    colof = {float(k): i for i, k in enumerate(B.vocab["species_key"])}
    hcol = np.array([colof.get(float(x), -1) if x == x else -1 for x in cl.reindex(H["box"]).to_numpy()])
    YH = np.zeros((len(hw), C), np.float32); okh = hcol >= 0; YH[np.flatnonzero(okh), hcol[okh]] = 1
    trw = np.zeros(len(B.wid), bool); trw[B.tr_rows] = True
    th, tg = trw[hw], trw[gw]
    YG = np.zeros((len(gw), C), np.float32)
    h0, h1 = np.clip(H["t0"], 0, 5), np.clip(H["t1"], 0, 5)
    hi = pd.Series(np.arange(len(hw))).groupby(hw).apply(np.array).to_dict()
    for w, ig in pd.Series(np.flatnonzero(tg)).groupby(gw[tg]).apply(np.array).items():
        ih = hi.get(w)
        if ih is not None:
            YG[ig] = (covers(G1["t0"][ig], G1["t1"][ig], h0[ih], h1[ih]).astype(np.float32) @ YH[ih] > 0)
    Xtr = np.concatenate([H["E"][th], G1["E"][tg]]).astype(np.float32); Ytr = np.concatenate([YH[th], YG[tg]])
    grp = np.concatenate([B.files[hw[th]], B.files[gw[tg]]]); haspos = Ytr.sum(0) > 0; nh = int(th.sum())
    print(f"train_fit crops: {nh} human + {tg.sum()} grid ({(YG[tg].sum(1) > 0).mean():.2f} of grid crops cover a call); "
          f"species with a positive: {haspos.sum()}", flush=True)
    LG = np.zeros((len(gw), C), np.float32); ig_tr = np.flatnonzero(tg)
    for f, (a_, b_) in enumerate(GroupKFold(5).split(Xtr, groups=grp)):
        oof = train_head(Xtr[a_], Ytr[a_], "linear", [Xtr[b_]])[0]
        bg = b_ >= nh; LG[ig_tr[b_[bg] - nh]] = oof[bg]; print("fold", f, "done", flush=True)
    LG[~tg] = train_head(Xtr, Ytr, "linear", [G1["E"][~tg].astype(np.float32)])[0]
    mx, mn, _ = aggregate(B, gw, LG, np.ones(len(gw), bool))
    T = [np.where(np.isnan(mx), NOCROP, mx), np.where(np.isnan(mn), NOCROP, mn)]
    for a in T:
        a[:, ~haspos] = np.nan
    S, lam = {}, {}

    def go(nm, ex):
        lam[nm], (_, s, _) = L.best(L.fit(B, ex)); S[nm] = s; np.save(out / f"S_{nm}.npy", s.astype(np.float32))
        print(f"{nm}: lam {lam[nm]} val {L.cm(B, s, 'val', Cc):.4f} test {L.cm(B, s, 'test', Cc):.4f} region {L.cm(B, s, 'test_region', Cc):.4f}", flush=True)
    go("NONE", []); go("L1_G1", F1); go("L1_G12", F1 + F2); go("L1_G1+T", F1 + T)
    go("L3_G1", F1 + bn); go("L3_G12", F1 + F2 + bn); go("L3_G1+T", F1 + T + bn); go("L3_G12+T", F1 + F2 + T + bn)
    rng = np.random.default_rng(SEED)
    res = {"lam": lam, "n_train": [nh, int(tg.sum())], "species_with_positive": int(haspos.sum()), "sets": {}, "vs_G1": {}}
    for nm, s in S.items():
        res["sets"][nm] = {k: L.cm(B, s, k, Cc) for k in ["val", "test", "test_region"]}
    for a, b in [("L1_G1", "L1_G12"), ("L1_G1", "L1_G1+T"), ("L3_G1", "L3_G12"), ("L3_G1", "L3_G1+T"), ("L3_G1", "L3_G12+T")]:
        res["vs_G1"][b] = {"test": L.diff(B, S[a], S[b], "test", rng, Cc), "region": L.diff(B, S[a], S[b], "test_region", rng, Cc),
                           "val": res["sets"][b]["val"] - res["sets"][a]["val"]}
    res["rules"] = {}
    for x in ["L3_G12", "L3_G1+T"]:
        d = res["vs_G1"][x]["test"]
        res["rules"][x] = "KEEP" if d["diff"] >= 0.01 and d["ci95"][0] > 0 else "NOT KEPT"
    ok = [x for x in ["L3_G12", "L3_G1+T"] if res["rules"][x] == "KEEP" and res["sets"][x]["val"] > res["sets"]["L3_G1"]["val"]]
    res["final_model"] = max(ok, key=lambda k: res["sets"][k]["val"]) if ok else "L3_G1"
    res["calibrated_test"] = {nm: L.calibrate(B, S[nm], Cc)["test"] for nm in ["L3_G1", "L3_G12", "L3_G1+T", "L3_G12+T"]}
    (out / "report.json").write_text(json.dumps(res, indent=2, default=float))
    print("vs G1:", json.dumps(res["vs_G1"], default=float))
    print("calibrated:", json.dumps({k: round(v["F1"], 4) for k, v in res["calibrated_test"].items()}))
    print("rules:", res["rules"], "| final model:", res["final_model"], "| DONE", flush=True)


if __name__ == "__main__":
    main()
