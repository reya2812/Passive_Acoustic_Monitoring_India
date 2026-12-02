"""Doc 42 stage 2: frame scores -> call intervals; theta picked on val; detector gate; pred_boxes.csv for b53.

Intervals: median filter (5 frames), frames >= theta, gaps < 0.1 s merged, intervals < 0.03 s dropped, scored by peak,
top 10 per window. theta in 0.10..0.90 picked on val by F1(recording-mean time recall, pooled interval precision) at
time-IoU 0.3 against all-taxa call-level boxes. Gate (doc 42): val recording-mean time recall >= 0.50 PROCEED,
0.30-0.50 WEAK, < 0.30 STOP. Output boxes have f0 = 0, f1 = 16000 (no band-pass in b46).

Usage: python b60_sed_intervals.py <feat_dir> <model_dir> <out_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

DT, TOPK, GAP, MINDUR = 0.01, 10, 0.10, 0.03
LOW = False
FOLDER = {"fit": "train_fit", "val": "val_all", "test": "test", "test_region": "test_region"}


def intervals(p, thr):
    on = median_filter(p.astype(np.float32), size=5, mode="nearest") >= thr
    if not on.any():
        return []
    d = np.diff(np.concatenate([[0], on.astype(np.int8), [0]]))
    st, en = np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1
    segs = []
    for s, e in zip(st, en):
        if segs and (s - segs[-1][1]) * DT < GAP:
            segs[-1][1] = e
        else:
            segs.append([s, e])
    out = [(s * DT, min((e + 1) * DT, 5.0), float(p[s:e + 1].max())) for s, e in segs if (e - s + 1) * DT >= MINDUR]
    return sorted(out, key=lambda r: -r[2])[:TOPK]


def tiou(g, p):
    inter = np.clip(np.minimum(g[:, None, 1], p[None, :, 1]) - np.maximum(g[:, None, 0], p[None, :, 0]), 0, None)
    return inter / ((g[:, 1] - g[:, 0])[:, None] + (p[:, 1] - p[:, 0])[None] - inter + 1e-9)


def score(ids, P, thr, G):
    """returns per-GT hit (aligned with G rows), #pred, #pred matched, intervals dict."""
    gi = {w: g for w, g in G.groupby("window_id")}
    hit = pd.Series(False, index=G.index); npred = nmat = 0; iv = {}
    for w, p in zip(ids, P):
        I = intervals(p, thr); iv[w] = I; npred += len(I)
        g = gi.get(w)
        if not I or g is None:
            continue
        M = tiou(g[["t0", "t1"]].to_numpy(float), np.array([[a, b] for a, b, _ in I])) >= 0.3
        hit.loc[g.index[M.any(1)]] = True; nmat += int(M.any(0).sum())
    return hit, npred, nmat, iv


def rec_mean(G, hit):
    return float(hit.groupby(G.file).mean().mean()) if len(G) else float("nan")


def main(fd, md, out):
    out.mkdir(parents=True, exist_ok=True)
    E = pd.read_csv(fd / "eval_boxes.csv")
    D = {g: (pd.read_csv(fd / f"ids_{g}.csv").window_id.to_numpy(), np.load(md / f"P_{g}.npy")) for g in FOLDER}
    Gv = E[E.group == "val"]
    best = None
    grid = np.round(np.arange(0.10, 0.91, 0.05), 2)
    if LOW:                                       # doc 48 WP5: zero-shot PANNs scores sit lower
        grid = np.r_[[0.02, 0.03, 0.05, 0.07], grid]
    for thr in grid:
        hit, npred, nmat, _ = score(*D["val"], thr, Gv)
        r, p = rec_mean(Gv, hit), nmat / max(npred, 1)
        f1 = 2 * r * p / max(r + p, 1e-9)
        print(f"theta {thr}: val rec-mean {r:.3f}  precision {p:.3f}  F1 {f1:.3f}", flush=True)
        if best is None or f1 > best[1]:
            best = (float(thr), f1, r, p)
    thr = best[0]; res = {"conf": thr, "theta_pick": {"F1": best[1], "R": best[2], "P": best[3]}}
    rows = []
    for g, (ids, P) in D.items():
        G = E[E.group == g]
        hit, npred, nmat, iv = score(ids, P, thr, G)
        for w, I in iv.items():
            rows += [(w, FOLDER[g], a, b, 0.0, 16000.0, c) for a, b, c in I]
        dur = (G.t1 - G.t0).to_numpy(); has = set(G.window_id)
        bird = (G.taxon_class == "Aves").to_numpy()
        r = {"rec_mean_time_recall@0.3": rec_mean(G, hit), "pooled_time_recall@0.3": float(hit.mean()),
             "precision@0.3": nmat / max(npred, 1), "n_recordings": int(G.file.nunique()), "n_calls": int(len(G)),
             "bird_pooled_time_recall@0.3": float(hit[bird].mean()) if bird.any() else None,
             "bird_rec_mean_time_recall@0.3": rec_mean(G[bird], hit[bird]) if bird.any() else None,
             "intervals_per_window_no_call": float(np.mean([len(iv[w]) for w in ids if w not in has] or [np.nan])),
             "intervals_per_window_with_call": float(np.mean([len(iv[w]) for w in ids if w in has] or [np.nan]))}
        for lab, m in [("dur<0.3s", dur < 0.3), ("dur0.3-1s", (dur >= 0.3) & (dur < 1)), ("dur>=1s", dur >= 1)]:
            r[f"recall_{lab}"] = float(hit[m].mean()) if m.any() else None
        for t in ["Aves", "Amphibia", "Mammalia", "Insecta"]:
            m = (G.taxon_class == t).to_numpy()
            if m.any():
                r[f"recall_{t}"] = float(hit[m].mean())
        res[g] = r
        print(g, json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}), flush=True)
    pd.DataFrame(rows, columns=["window_id", "folder", "t0", "t1", "f0", "f1", "conf"]).to_csv(out / "pred_boxes.csv", index=False)
    rv = res["val"]["rec_mean_time_recall@0.3"]; res["gate_measure"] = rv
    res["gate"] = "PROCEED" if rv >= 0.5 else ("WEAK" if rv >= 0.3 else "STOP")
    print(f"theta {thr}; GATE: {res['gate']} (val rec-mean time recall {rv:.3f})", flush=True)
    (out / "metrics.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    LOW = len(sys.argv) > 4 and sys.argv[4] == "low"
    main(*(Path(a) for a in sys.argv[1:4]))
