"""Doc 33: detector predictions on every window + box recall / precision vs human boxes.

1. Predict (conf >= 0.01) on folders det_val, val_all, test, test_region, train_fit -> pred_boxes.csv
   (window_id, folder, t0, t1, f0, f1 in s / Hz, conf). These are the boxes step 3 uses.
2. Pick the confidence threshold on det_val maximising F1 at IoU >= 0.3 (birds), then report on val / test /
   test_region: recall @ IoU 0.3 / 0.5, time-only IoU 0.3 recall, precision @ 0.3 (underestimate: unlabelled calls
   count as false), predicted boxes per window in windows with no labelled bird box, mammal recall (zero-shot).
3. Gate (doc 33): val recall@0.3 >= 0.50 PROCEED, 0.30-0.50 WEAK, < 0.30 STOP.

Usage: python b51_det_eval.py <dataset_dir> <best.pt> <out_dir> [imgsz]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

FOLDERS = ["det_val", "val_all", "test", "test_region", "train_fit"]
IW, IH, FMAX = 640, 320, 16000.0


def predict(ds, wts, out, imgsz=640):
    from ultralytics import YOLO, RTDETR
    meta = json.loads((ds / "meta.json").read_text()) if (ds / "meta.json").exists() else {}
    IW, IH = meta.get("iw", 640), meta.get("ih", 320)
    m = (RTDETR if "rtdetr" in str(wts) else YOLO)(wts); rows = []
    for f in FOLDERS:
        imgs = sorted((ds / f / "images").glob("*.png"))
        for i in range(0, len(imgs), 256):
            for r in m.predict([str(p) for p in imgs[i:i + 256]], conf=0.01, imgsz=imgsz, verbose=False, max_det=100):
                wid = Path(r.path).stem
                for (x0, y0, x1, y1), c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                    rows.append((wid, f, x0 / IW * 5, x1 / IW * 5, (1 - y1 / IH) * FMAX, (1 - y0 / IH) * FMAX, float(c)))
        print(f"predicted {f}: {len(imgs)} images", flush=True)
    P = pd.DataFrame(rows, columns=["window_id", "folder", "t0", "t1", "f0", "f1", "conf"])
    P.to_csv(out / "pred_boxes.csv", index=False)
    return P


def iou(a, b, time_only=False):
    """a: [n,4] (t0,t1,f0,f1), b: [m,4] -> [n,m] IoU in normalised (time/5, freq/16k) space."""
    t = np.clip(np.minimum(a[:, None, 1], b[None, :, 1]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None) / 5
    ua = (a[:, 1] - a[:, 0]) / 5; ub = (b[:, 1] - b[:, 0]) / 5
    if time_only:
        return t / (ua[:, None] + ub[None, :] - t + 1e-9)
    f = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 2], b[None, :, 2]), 0, None) / FMAX
    sa = ua * (a[:, 3] - a[:, 2]) / FMAX; sb = ub * (b[:, 3] - b[:, 2]) / FMAX
    inter = t * f
    return inter / (sa[:, None] + sb[None, :] - inter + 1e-12)


def match(G, P, thr, time_only=False):
    """per-window any-match: returns (#gt matched, #gt, #pred matched, #pred)."""
    gm = gt = pm = pt = 0
    pg = {w: g for w, g in P.groupby("window_id")}
    for w, g in G.groupby("window_id"):
        p = pg.get(w)
        gt += len(g)
        if p is None or p.empty:
            continue
        M = iou(g[["t0", "t1", "f0", "f1"]].to_numpy(float), p[["t0", "t1", "f0", "f1"]].to_numpy(float), time_only) >= thr
        gm += int(M.any(1).sum())
    for w, p in pg.items():
        pt += len(p)
        g = G[G.window_id == w] if w in set(G.window_id) else None
        if g is None or g.empty:
            continue
        M = iou(g[["t0", "t1", "f0", "f1"]].to_numpy(float), p[["t0", "t1", "f0", "f1"]].to_numpy(float)) >= thr
        pm += int(M.any(0).sum())
    return gm, gt, pm, pt


def gt_hits(G, P, thr, time_only=False):
    """boolean per row of G: matched by any prediction in the same window."""
    pg = {w: g[["t0", "t1", "f0", "f1"]].to_numpy(float) for w, g in P.groupby("window_id")}
    h = np.zeros(len(G), bool)
    for i, r in enumerate(G[["window_id", "t0", "t1", "f0", "f1"]].itertuples(index=False)):
        p = pg.get(r.window_id)
        if p is not None:
            h[i] = (iou(np.array([[r.t0, r.t1, r.f0, r.f1]]), p, time_only) >= thr).any()
    return h


def rec_mean(G, h):
    return float(pd.Series(h, index=G.file.to_numpy()).groupby(level=0).mean().mean()) if len(G) else float("nan")


def main(ds, wts, out, imgsz=640):
    out.mkdir(parents=True, exist_ok=True)
    P = pd.read_csv(out / "pred_boxes.csv") if (out / "pred_boxes.csv").exists() else predict(ds, wts, out, imgsz)
    B = pd.read_csv(ds / "boxes_eval.csv"); Wn = pd.read_csv(ds / "windows.csv")
    B = B.assign(t0=B.t0.clip(0, 5), t1=B.t1.clip(0, 5))
    birds, mams = B[B.taxon_class == "Aves"], B[B.taxon_class == "Mammalia"]
    res = {}
    Gv = birds[birds.window_id.isin(Wn[(Wn.folder == "val_all") & Wn.has].window_id)]   # det_val = val windows with a bird box
    Pv = P[P.folder == "det_val"]
    best = None
    v2 = (ds / "meta.json").exists()     # doc 35: recording-mean recall for the pick and the gate
    for c in np.round(np.arange(0.05, 0.95, 0.025), 3):
        gm, gt, pm, pt = match(Gv, Pv[Pv.conf >= c], 0.3)
        r, p = gm / max(gt, 1), pm / max(pt, 1)
        if v2:
            r = rec_mean(Gv, gt_hits(Gv, Pv[Pv.conf >= c], 0.3))
        f1 = 2 * r * p / max(r + p, 1e-9)
        if best is None or f1 > best[1]:
            best = (float(c), f1, r, p)
    conf = best[0]; res["conf"] = conf
    assert len(Gv) > 0 and best[1] > 0, "threshold pick found no val boxes"
    res["conf_pick"] = {"F1@0.3": best[1], "R": best[2], "P": best[3]}
    print(f"val-picked conf {conf} (F1@0.3 {best[1]:.3f}, R {best[2]:.3f}, P {best[3]:.3f})", flush=True)
    for name, fold in [("val", "val_all"), ("test", "test"), ("test_region", "test_region")]:
        wins = Wn[Wn.folder == fold]
        Pf = P[(P.folder == fold) & (P.conf >= conf)]
        G = birds[birds.window_id.isin(wins.window_id)]
        r = {}
        for thr in (0.3, 0.5):
            gm, gt, pm, pt = match(G, Pf, thr)
            r[f"recall@{thr}"] = gm / max(gt, 1); r[f"precision@{thr}"] = pm / max(pt, 1)
        gm, gt, _, _ = match(G, Pf, 0.3, time_only=True); r["recall_time@0.3"] = gm / max(gt, 1)
        h = gt_hits(G, Pf, 0.3)
        r["recording_mean_recall@0.3"] = rec_mean(G, h); r["n_recordings"] = int(G.file.nunique())
        dur = (G.t1 - G.t0).to_numpy(); fm = ((G.f0 + G.f1) / 2).to_numpy()
        for lab, m in [("dur<0.3s", dur < 0.3), ("dur0.3-1s", (dur >= 0.3) & (dur < 1)), ("dur>=1s", dur >= 1),
                       ("f<2k", fm < 2000), ("f2-4k", (fm >= 2000) & (fm < 4000)), ("f4-8k", (fm >= 4000) & (fm < 8000)),
                       ("f>=8k", fm >= 8000)]:
            r[f"recall@0.3_{lab}"] = float(h[m].mean()) if m.any() else None
        r["n_bird_boxes"] = int(len(G)); r["n_pred"] = int(len(Pf))
        empty = wins[~wins.has].window_id
        r["pred_per_window_no_bird_box"] = float(Pf.window_id.isin(empty).sum() / max(len(empty), 1))
        r["pred_per_window_with_bird_box"] = float(Pf.window_id.isin(wins[wins.has].window_id).sum() / max(wins.has.sum(), 1))
        Gm = mams[mams.window_id.isin(wins.window_id)]
        if len(Gm):
            gm, gt, _, _ = match(Gm, Pf, 0.3); r["mammal_recall@0.3"] = gm / gt; r["n_mammal_boxes"] = int(gt)
        res[name] = r
        print(name, json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}), flush=True)
    rv = res["val"]["recording_mean_recall@0.3" if v2 else "recall@0.3"]; res["gate_measure"] = rv
    res["gate"] = "PROCEED" if rv >= 0.5 else ("WEAK" if rv >= 0.3 else "STOP")
    print("GATE:", res["gate"], flush=True)
    (out / "metrics.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main(*(Path(a) for a in sys.argv[1:4]), *([int(sys.argv[4])] if len(sys.argv) > 4 else []))
