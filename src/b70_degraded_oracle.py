"""Doc 48 WP7 (degraded-oracle curve) and WP2-L2 (fixed-slot features), from per-box Perch scores (b46 --save_boxes).

WP7: human timing boxes (doc 41 check A input) kept at fraction f in {1.0, 0.7, 0.5, 0.3} (independent per box, seed
1404), plus CRNN false alarms (CRNN intervals with time-IoU < 0.3 to every human call box in the window) at
{none, random half, all}. Each version -> Bmax / Bmean per window (no box -> whole-clip P) -> b47 L1 fit (lam on val)
-> test / Jharkhand cmAP minus NONE. Reports the realised recall / false-alarm rate per window.
L2: L1 features + 2nd and 3rd largest per-call logit (missing -> P) + number of calls (capped at 10, /10), for the
human-timing and the CRNN boxes; L2 beats L1 only if test diff >= +0.01 with CI lo > 0 (doc 48).

Usage: python b70_degraded_oracle.py <repo> <team_baselines_dir> <learned_fusion_dir> <human_box_dir> <crnn_box_dir> <out_dir> wp7|l2 [--job k/n]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import b64_fitlib as L  # noqa: E402


def load_boxes(d):
    fs = sorted(Path(d).glob("BOX_shard*_part*.npz"))
    assert fs, f"no BOX files in {d}"
    z = [np.load(f) for f in fs]
    return {k: np.concatenate([x[k] for x in z]) for k in ["wid", "box", "t0", "t1", "P"]}


def aggregate(B, wi, P, sel):
    """per-window max / mean / 2nd / 3rd / count over selected boxes; windows without boxes -> NaN."""
    n, C = len(B.wid), P.shape[1]
    w, p = wi[sel], P[sel].astype(np.float32)
    mx = np.full((n, C), -np.inf, np.float32); np.maximum.at(mx, w, p)
    sm = np.zeros((n, C), np.float32); np.add.at(sm, w, p)
    cnt = np.bincount(w, minlength=n).astype(np.float32)
    has = cnt > 0
    mx[~has] = np.nan; mn = np.where(has[:, None], sm / np.maximum(cnt, 1)[:, None], np.nan)
    return mx, mn, cnt


def topk_extra(B, wi, P, sel):
    """2nd and 3rd largest per window and species (NaN if fewer calls)."""
    n, C = len(B.wid), P.shape[1]
    s2 = np.full((n, C), np.nan, np.float32); s3 = s2.copy()
    w, p = wi[sel], P[sel].astype(np.float32)
    order = np.argsort(w, kind="stable"); w, p = w[order], p[order]
    starts = np.flatnonzero(np.r_[True, w[1:] != w[:-1]]); ends = np.r_[starts[1:], len(w)]
    for a, b in zip(starts, ends):
        if b - a >= 2:
            srt = -np.sort(-p[a:b], 0); s2[w[a]] = srt[1]
            if b - a >= 3:
                s3[w[a]] = srt[2]
    return s2, s3


def fill(B, X):
    return np.where(np.isnan(X), B.P, X)


def main():
    ap = argparse.ArgumentParser()
    for k in ["repo", "tdir", "lfdir", "hdir", "cdir", "out", "mode"]:
        ap.add_argument(k)
    ap.add_argument("--job", default="0/1")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    B = L.Base(Path(a.repo), Path(a.tdir), Path(a.lfdir)); rng = np.random.default_rng(L.SEED)
    pos = {w: i for i, w in enumerate(B.wid)}
    Hb, Cb = load_boxes(a.hdir), load_boxes(a.cdir)
    hw = np.array([pos[w] for w in Hb["wid"]]); cw = np.array([pos[w] for w in Cb["wid"]])
    # NONE reference (same as b47 / doc 41)
    lam0, (_, S_none, _) = L.best(L.fit(B, []))
    if a.mode == "wp7":
        ht0, ht1 = np.clip(Hb["t0"], 0, 5), np.clip(Hb["t1"], 0, 5)
        hb = {}
        for i, w in enumerate(hw):
            hb.setdefault(w, []).append((ht0[i], ht1[i]))
        fa = np.zeros(len(cw), bool)
        for i, w in enumerate(cw):
            g = hb.get(w, [])
            t0, t1 = Cb["t0"][i], Cb["t1"][i]
            io = [max(0, min(t1, b1) - max(t0, b0)) / (max(t1, b1) - min(t0, b0) + 1e-9) for b0, b1 in g]
            fa[i] = not io or max(io) < 0.3
        configs = [(f, r) for f in [1.0, 0.7, 0.5, 0.3] for r in ["none", "half", "all"]]
        k, n = map(int, a.job.split("/"))
        res = {}
        for ci, (f, r) in enumerate(configs):
            if ci % n != k:
                continue
            rr = np.random.default_rng(L.SEED + ci)
            keep_h = rr.random(len(hw)) < f
            keep_c = fa & (rr.random(len(cw)) < {"none": 0.0, "half": 0.5, "all": 1.0}[r])
            P = np.concatenate([Hb["P"], Cb["P"]]); wi = np.concatenate([hw, cw]); sel = np.r_[keep_h, keep_c]
            mx, mn, cnt = aggregate(B, wi, P, sel)
            lam, (v, S, _) = L.best(L.fit(B, [fill(B, mx), fill(B, mn)]))
            ev = B.sp["test"]
            e = {"keep_fraction": f, "false_alarms": r, "lam": lam, "val": v,
                 "fa_per_window_test": float(keep_c[B.sp["test"][cw]].sum() / ev.sum()),
                 "test_cmAP": L.cm(B, S, "test"), "region_cmAP": L.cm(B, S, "test_region"),
                 "test_minus_NONE": L.diff(B, S_none, S, "test", rng),
                 "region_minus_NONE": L.diff(B, S_none, S, "test_region", rng)}
            res[f"keep{f}_fa_{r}"] = e
            print(f"keep {f} FA {r}: FA/window(test) {e['fa_per_window_test']:.2f}  test {e['test_cmAP']:.4f} "
                  f"({e['test_minus_NONE']['diff']:+.4f} {np.round(e['test_minus_NONE']['ci95'], 3).tolist()})  "
                  f"region {e['region_minus_NONE']['diff']:+.4f}", flush=True)
        (out / f"wp7_job{k}.json").write_text(json.dumps(res, indent=2, default=float))
    else:
        res = {}
        for nm, bx, wi in [("human_timing", Hb, hw), ("crnn", Cb, cw)]:
            sel = np.ones(len(wi), bool)
            mx, mn, cnt = aggregate(B, wi, bx["P"], sel); s2, s3 = topk_extra(B, wi, bx["P"], sel)
            cntf = np.repeat((np.minimum(cnt, 10) / 10)[:, None], B.P.shape[1], 1)
            l1 = L.best(L.fit(B, [fill(B, mx), fill(B, mn)]))
            l2 = L.best(L.fit(B, [fill(B, mx), fill(B, mn), fill(B, s2), fill(B, s3), cntf]))
            d = L.diff(B, l1[1][1], l2[1][1], "test", rng)
            res[nm] = {"L1": {"lam": l1[0], "test": L.cm(B, l1[1][1], "test"), "region": L.cm(B, l1[1][1], "test_region")},
                       "L2": {"lam": l2[0], "test": L.cm(B, l2[1][1], "test"), "region": L.cm(B, l2[1][1], "test_region")},
                       "L2_minus_L1_test": d, "L2_minus_L1_region": L.diff(B, l1[1][1], l2[1][1], "test_region", rng),
                       "L1_minus_NONE_test": L.diff(B, S_none, l1[1][1], "test", rng),
                       "decision": "SLOTS HELP" if d["diff"] >= 0.01 and d["ci95"][0] > 0 else "SLOTS ADD NOTHING"}
            print(nm, json.dumps(res[nm], default=float), flush=True)
        (out / "l2.json").write_text(json.dumps(res, indent=2, default=float))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
