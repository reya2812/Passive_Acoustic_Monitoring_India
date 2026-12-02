"""Doc 52 test A: combine the YOLO (v2) and CRNN time detectors into one set of call intervals (timing only).

Per detector, intervals per window:
  CRNN: b60 intervals from frame probabilities P_{group}.npy at threshold theta.
  YOLO: boxes with conf >= theta from pred_boxes.csv, frequency dropped, time-NMS at tIoU 0.5, top 10 per window.
Thresholds, two settings, both picked on val only:
  F1     : each detector's own val-picked threshold (metrics.json "conf"), as used before.
  RECALL : per detector, the lowest grid threshold whose val false intervals (time-IoU < 0.3 to every call in the
           window) are <= 0.32 per window; two detectors together then stay within the 0.64 per window that cost
           about 0.01 in doc 49 WP7.
Union: pool both detectors' intervals, score = conf / theta_d, time-NMS at tIoU 0.5, top 10 per window.
Chosen setting (doc 52, fixed in advance): UNION-RECALL if its val false intervals per window <= 0.64, else UNION-F1.
Recall = recording-mean time recall at tIoU 0.3 against all-taxa call boxes (same as b60 / doc 45).
Writes pred_boxes.csv (chosen union, f0 0, f1 16000) + metrics.json (conf 0 so b53 keeps all) + report.json.

Usage: python b72_det_union.py <sed_feats_dir> <crnn_model_dir> <crnn_eval_dir> <yolo_eval_dir> <out_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import b60_sed_intervals as b60  # noqa: E402

GROUPS = {"fit": "train_fit", "val": "val_all", "test": "test", "test_region": "test_region"}
CGRID = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8, 0.9]
YGRID = [0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.7]


def nms(I, k=10, thr=0.5):
    """I list of (t0, t1, score) -> kept list, highest score first."""
    keep = []
    for a in sorted(I, key=lambda r: -r[2]):
        if all(max(0, min(a[1], b[1]) - max(a[0], b[0])) / (max(a[1], b[1]) - min(a[0], b[0]) + 1e-9) < thr for b in keep):
            keep.append(a)
            if len(keep) == k:
                break
    return keep


def crnn_iv(ids, P, thr):
    return {w: [(a, b, c / thr) for a, b, c in b60.intervals(p, thr)] for w, p in zip(ids, P)}


def yolo_iv(Y, thr):
    Y = Y[Y.conf >= thr]
    return {w: nms([(a, b, c / thr) for a, b, c in zip(g.t0.clip(0, 5), g.t1.clip(0, 5), g.conf)])
            for w, g in Y.groupby("window_id")}


def evaluate(iv, ids, G):
    """rec-mean recall @0.3, pooled recall, false intervals per window, intervals per window."""
    gi = {w: g for w, g in G.groupby("window_id")}
    hit = pd.Series(False, index=G.index); fa = n = 0
    for w in ids:
        I = iv.get(w, [])
        n += len(I)
        if not I:
            continue
        g = gi.get(w)
        if g is None:
            fa += len(I); continue
        M = b60.tiou(g[["t0", "t1"]].to_numpy(float), np.array([[a, b] for a, b, _ in I])) >= 0.3
        hit.loc[g.index[M.any(1)]] = True; fa += int((~M.any(0)).sum())
    return {"rec_mean_recall": b60.rec_mean(G, hit), "pooled_recall": float(hit.mean()),
            "false_per_window": fa / len(ids), "intervals_per_window": n / len(ids),
            "recall_dur<0.3s": float(hit[(G.t1 - G.t0) < 0.3].mean())}


def main(fd, cm, ce, ye, out):
    out.mkdir(parents=True, exist_ok=True)
    E = pd.read_csv(fd / "eval_boxes.csv")
    ids = {g: pd.read_csv(fd / f"ids_{g}.csv").window_id.to_numpy() for g in GROUPS}
    Pc = {g: np.load(cm / f"P_{g}.npy") for g in GROUPS}
    Yall = pd.read_csv(ye / "pred_boxes.csv")
    Yg = {g: Yall[Yall.folder == f] for g, f in GROUPS.items()}
    G = {g: E[E.group == g] for g in GROUPS}
    th = {"F1": {"crnn": json.load(open(ce / "metrics.json"))["conf"], "yolo": json.load(open(ye / "metrics.json"))["conf"]}}
    rep = {"grid_val": {"crnn": {}, "yolo": {}}}
    pick = {}
    for name, grid, fn in [("crnn", CGRID, lambda t: crnn_iv(ids["val"], Pc["val"], t)),
                           ("yolo", YGRID, lambda t: yolo_iv(Yg["val"], t))]:
        for t in grid:
            r = evaluate(fn(t), ids["val"], G["val"]); rep["grid_val"][name][t] = r
            print(f"{name} theta {t}: val recall {r['rec_mean_recall']:.3f}  false/window {r['false_per_window']:.2f}", flush=True)
        ok = [t for t in grid if rep["grid_val"][name][t]["false_per_window"] <= 0.32]
        pick[name] = min(ok) if ok else max(grid)
    th["RECALL"] = pick
    rep["thresholds"] = th
    res, ivs = {}, {}
    for setting, t in th.items():
        for g in GROUPS:
            c, y = crnn_iv(ids[g], Pc[g], t["crnn"]), yolo_iv(Yg[g], t["yolo"])
            u = {w: nms(c.get(w, []) + y.get(w, [])) for w in ids[g]}
            ivs[(setting, g)] = u
            for nm, iv in [("crnn", c), ("yolo", y), ("union", u)]:
                res.setdefault(f"{nm.upper()}-{setting}", {})[g] = evaluate(iv, ids[g], G[g])
    for k, v in res.items():
        print(k, {g: {m: round(x, 3) for m, x in r.items()} for g, r in v.items() if g != "fit"}, flush=True)
    chosen = "RECALL" if res["UNION-RECALL"]["val"]["false_per_window"] <= 0.64 else "F1"
    if len(sys.argv) > 6:                         # doc 52 amendment: force a setting (post hoc, labelled)
        chosen = sys.argv[6]
    rows = [(w, GROUPS[g], a, b, 0.0, 16000.0, c) for g in GROUPS for w, I in ivs[(chosen, g)].items() for a, b, c in I]
    pd.DataFrame(rows, columns=["window_id", "folder", "t0", "t1", "f0", "f1", "conf"]).to_csv(out / "pred_boxes.csv", index=False)
    rep.update({"results": res, "chosen": f"UNION-{chosen}"})
    rv = res[f"UNION-{chosen}"]["val"]["rec_mean_recall"]
    gate = "PROCEED" if rv >= 0.5 else ("WEAK" if rv >= 0.3 else "STOP")
    (out / "metrics.json").write_text(json.dumps({"conf": 0.0, "gate": gate, "chosen": f"UNION-{chosen}", "thresholds": th[chosen],
                                                  **{g: res[f'UNION-{chosen}'][g] for g in GROUPS}}, indent=2))
    (out / "report.json").write_text(json.dumps(rep, indent=2, default=float))
    v = res[f"UNION-{chosen}"]
    print(f"CHOSEN UNION-{chosen}: val recall {v['val']['rec_mean_recall']:.3f}, test {v['test']['rec_mean_recall']:.3f}, "
          f"Jharkhand {v['test_region']['rec_mean_recall']:.3f}", flush=True)


if __name__ == "__main__":
    main(*(Path(a) for a in sys.argv[1:6]))
