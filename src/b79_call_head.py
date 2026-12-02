"""Doc 57 test 3: a call head trained on Perch embeddings of call crops vs frozen Perch on the same crops.

Inputs: b78 BOX files with embeddings for human boxes and UNION-F1 detector intervals.
Labels (train_fit only): human crop -> its own species; detector crop -> species of every human box it matches
(time-IoU >= 0.3), or none. Heads: linear (logistic) and MLP (1536-512-362, ReLU, dropout 0.3); BCE, Adam lr 1e-3,
wd 1e-4, batch 512, 30 / 20 epochs, seed 1404; embeddings standardised on the training crops. train_fit crops get
5-fold out-of-fold logits (GroupKFold by recording); val / test / Jharkhand crops use the head fit on all train_fit.
Window features = max / mean of head logits over the window's crops; no crop -> -8; species with no train_fit
positive -> NaN (-> 0 in the fit). Linear vs MLP picked on val cmAP of F_D + T_D.
Rule: HELPS if test cmAP(F_D + T_D) - cmAP(F_D) >= +0.01 with CI lo > 0.

Usage: python b79_call_head.py <repo> <tdir> <lfdir> <bn_dir> <human_emb_dir> <det_emb_dir> <calls_csv> <out>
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
from b77_gain_decomp import tiou  # noqa: E402

SEED, NOCROP = 1404, -8.0


def load(d):
    fs = sorted(Path(d).glob("BOX_shard*_part*.npz")); assert fs, d
    z = [np.load(f) for f in fs]
    return {k: np.concatenate([x[k] for x in z]) for k in ["wid", "box", "t0", "t1", "P", "E"]}


def train_head(X, Y, kind, Xte_list):
    torch.manual_seed(SEED); np.random.seed(SEED)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xt = torch.tensor((X - mu) / sd, dtype=torch.float32); Yt = torch.tensor(Y, dtype=torch.float32)
    d, C = X.shape[1], Y.shape[1]
    if kind == "linear":
        m, ep = torch.nn.Linear(d, C), 30
    else:
        m, ep = torch.nn.Sequential(torch.nn.Linear(d, 512), torch.nn.ReLU(), torch.nn.Dropout(0.3), torch.nn.Linear(512, C)), 20
    opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4); lf = torch.nn.BCEWithLogitsLoss()
    g = torch.Generator().manual_seed(SEED)
    for _ in range(ep):
        m.train()
        for idx in torch.randperm(len(Xt), generator=g).split(512):
            opt.zero_grad(); lf(m(Xt[idx]), Yt[idx]).backward(); opt.step()
    m.eval()
    with torch.no_grad():
        return [m(torch.tensor((Z - mu) / sd, dtype=torch.float32)).numpy() for Z in Xte_list]


def main():
    repo, tdir, lfdir, bdir, hdir, ddir, calls, out = sys.argv[1:9]
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(16)
    B = L.Base(Path(repo), Path(tdir), Path(lfdir)); rng = np.random.default_rng(SEED)
    pos = {w: i for i, w in enumerate(B.wid)}; C = B.P.shape[1]
    H, D = load(hdir), load(ddir)
    hw = np.array([pos[w] for w in H["wid"]]); dw = np.array([pos[w] for w in D["wid"]])
    # labels
    cl = pd.read_csv(calls, usecols=["box_id", "species_key"]).drop_duplicates("box_id").set_index("box_id").species_key
    colof = {float(k): i for i, k in enumerate(B.vocab["species_key"])}
    hcol = np.array([colof.get(float(x), -1) if x == x else -1 for x in cl.reindex(H["box"]).to_numpy()])
    YH = np.zeros((len(hw), C), np.float32); okh = hcol >= 0; YH[np.flatnonzero(okh), hcol[okh]] = 1
    YD = np.zeros((len(dw), C), np.float32)
    h0, h1 = np.clip(H["t0"], 0, 5), np.clip(H["t1"], 0, 5)
    d0, d1 = np.clip(D["t0"], 0, 5), np.clip(D["t1"], 0, 5)
    hi = pd.Series(np.arange(len(hw))).groupby(hw).apply(np.array).to_dict()
    for w, idd in pd.Series(np.arange(len(dw))).groupby(dw).apply(np.array).items():
        ih = hi.get(w)
        if ih is None:
            continue
        M = tiou(d0[idd], d1[idd], h0[ih], h1[ih]) >= 0.3
        YD[idd] = (M.astype(np.float32) @ YH[ih] > 0).astype(np.float32)
    trw = np.zeros(len(B.wid), bool); trw[B.tr_rows] = True
    th, td = trw[hw], trw[dw]
    Xtr = np.concatenate([H["E"][th], D["E"][td]]).astype(np.float32)
    Ytr = np.concatenate([YH[th], YD[td]])
    gtr = np.concatenate([B.files[hw[th]], B.files[dw[td]]])
    haspos = Ytr.sum(0) > 0
    print(f"train_fit crops: {th.sum()} human + {td.sum()} detector ({(YD[td].sum(1) > 0).mean():.2f} of detector crops "
          f"match a call); species with a positive: {haspos.sum()}", flush=True)
    res = {"n_train_crops": int(len(Xtr)), "species_with_positive": int(haspos.sum())}
    NONE = L.best(L.fit(B, []))[1][1]
    bn = list(B.kind(bdir, "BN", fill="P"))
    mxF, mnF, _ = aggregate(B, dw, D["P"], np.ones(len(dw), bool)); FD = [fill(B, mxF), fill(B, mnF)]
    mxH, mnH, _ = aggregate(B, hw, H["P"], np.ones(len(hw), bool)); FH = [fill(B, mxH), fill(B, mnH)]
    fitted = {}
    for kind in ["linear", "mlp"]:
        # head logits for every crop: out-of-fold on train_fit, full fit elsewhere
        LH = np.zeros((len(hw), C), np.float32); LD = np.zeros((len(dw), C), np.float32)
        ih_tr, id_tr = np.flatnonzero(th), np.flatnonzero(td); nh = len(ih_tr)
        for f, (a_, b_) in enumerate(GroupKFold(5).split(Xtr, groups=gtr)):
            oof = train_head(Xtr[a_], Ytr[a_], kind, [Xtr[b_]])[0]
            bh, bd = b_[b_ < nh], b_[b_ >= nh] - nh
            LH[ih_tr[bh]] = oof[: len(bh)]; LD[id_tr[bd]] = oof[len(bh):]
            print(f"{kind} fold {f} done", flush=True)
        r_h, r_d = train_head(Xtr, Ytr, kind, [H["E"][~th].astype(np.float32), D["E"][~td].astype(np.float32)])
        LH[~th] = r_h; LD[~td] = r_d
        LH[:, ~haspos] = np.nan; LD[:, ~haspos] = np.nan

        def win(wi, Lg):
            mx, mn, _ = aggregate(B, wi, np.nan_to_num(Lg, nan=0.0), np.ones(len(wi), bool))
            mx = np.where(np.isnan(mx), NOCROP, mx); mn = np.where(np.isnan(mn), NOCROP, mn)
            mx[:, ~haspos] = np.nan; mn[:, ~haspos] = np.nan
            return [mx, mn]
        TD, TH = win(dw, LD), win(hw, LH)
        sys_ = {"F_D": FD, "T_D": TD, "F_D+T_D": FD + TD, "F_D+BN": FD + bn, "F_D+T_D+BN": FD + TD + bn,
                "F_H": FH, "F_H+T_H": FH + TH}
        S = {nm: L.best(L.fit(B, ex)) for nm, ex in sys_.items()}
        fitted[kind] = S
        print(kind, {nm: round(L.cm(B, s[1][1], "val"), 4) for nm, s in S.items()}, flush=True)
    kind = max(fitted, key=lambda k: L.cm(B, fitted[k]["F_D+T_D"][1][1], "val"))
    S = {nm: s[1][1] for nm, s in fitted[kind].items()}
    res["picked_on_val"] = kind
    res["val_FD_TD"] = {k: L.cm(B, fitted[k]["F_D+T_D"][1][1], "val") for k in fitted}
    res["systems"] = {nm: {"lam": fitted[kind][nm][0], "val": L.cm(B, s, "val"), "test": L.cm(B, s, "test"),
                           "region": L.cm(B, s, "test_region"),
                           "test_minus_NONE": L.diff(B, NONE, s, "test", rng),
                           "region_minus_NONE": L.diff(B, NONE, s, "test_region", rng)} for nm, s in S.items()}
    d = L.diff(B, S["F_D"], S["F_D+T_D"], "test", rng)
    res["rule"] = {"FD_TD_minus_FD_test": d, "region": L.diff(B, S["F_D"], S["F_D+T_D"], "test_region", rng),
                   "val": L.cm(B, S["F_D+T_D"], "val") - L.cm(B, S["F_D"], "val"),
                   "decision": "HELPS" if d["diff"] >= 0.01 and d["ci95"][0] > 0 else "NOT SHOWN"}
    res["L3"] = {"FD_TD_BN_minus_FD_BN_test": L.diff(B, S["F_D+BN"], S["F_D+T_D+BN"], "test", rng),
                 "region": L.diff(B, S["F_D+BN"], S["F_D+T_D+BN"], "test_region", rng)}
    res["human"] = {"FH_TH_minus_FH_test": L.diff(B, S["F_H"], S["F_H+T_H"], "test", rng)}
    allc = np.flatnonzero(B.inf)
    res["calibrated_test"] = {nm: L.calibrate(B, S[nm], allc)["test"] for nm in ["F_D+BN", "F_D+T_D+BN"]}
    (out / "metrics.json").write_text(json.dumps(res, indent=2, default=float))
    for nm, r in res["systems"].items():
        t = r["test_minus_NONE"]
        print(f"{nm:12s} val {r['val']:.4f} test {r['test']:.4f} region {r['region']:.4f}  vs NONE {t['diff']:+.4f} {np.round(t['ci95'], 3).tolist()}")
    print("picked", kind, "| rule:", json.dumps(res["rule"], default=float))
    print("L3:", json.dumps(res["L3"], default=float)); print("human:", json.dumps(res["human"], default=float))
    print("calibrated:", json.dumps(res["calibrated_test"], default=float))
    print("DECISION:", res["rule"]["decision"], "DONE", flush=True)


if __name__ == "__main__":
    main()
