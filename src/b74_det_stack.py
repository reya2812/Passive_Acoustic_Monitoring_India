"""Doc 54 test 2: learned combination of several call-timing detectors, aimed at fewer false alarms.

Sources (timing only), each turned into candidate intervals at HALF its own val-picked threshold (more candidates,
the combiner removes the bad ones):
  crnn     : doc 45 CRNN          frame scores P_{g}.npy -> b60.intervals
  crnn_r   : doc 52 robust CRNN   frame scores P_{g}.npy -> b60.intervals
  yolo     : detector v2 boxes    pred_boxes.csv, conf >= theta/2, time-NMS 0.5, top 10
  bnact    : doc 54 test 3 BirdNET activity frame scores -> b60.intervals
Side A (models that never saw the windows) gives train_fit candidates; side B gives val / test / Jharkhand.

Per candidate features: source (one-hot), score / theta_source, log duration, distance to window edge, number of OTHER
sources with an interval at time-IoU >= 0.3, max normalised score among those, number of candidates in the window.
Label: time-IoU >= 0.3 with any call-level box (all taxa).
Model: sklearn HistGradientBoostingClassifier (seed 1404), trained on train_fit candidates.
  train_fit probabilities: 5-fold cross-fitting grouped by recording (each fold predicted by a model that did not see it).
  val / test / Jharkhand: model fit on all train_fit candidates.
Per window: time-NMS 0.5 on probability, top 10. Threshold tau (grid 0.05..0.95 step 0.05) = the LOWEST tau with val
false intervals per window <= 0.64 (lowering tau only adds intervals, so this maximises recall under the cap; this
fixes the doc 52 rule error). Writes <out_fit> and <out_main> (pred_boxes.csv, metrics.json with conf 0).

Usage: python b74_det_stack.py <sed_feats> <out_fit> <out_main> \
          --a crnn=DIR,crnn_r=DIR,yolo=EVALDIR,bnact=DIR --b crnn=DIR,... --theta crnn=EVALDIR,crnn_r=EVALDIR,yolo=EVALDIR,bnact=EVALDIR
  (frame-score sources: DIR holds P_{g}.npy; yolo: DIR holds pred_boxes.csv; --theta dirs hold metrics.json "conf")
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).parent))
import b60_sed_intervals as b60  # noqa: E402
from b72_det_union import nms, evaluate, GROUPS  # noqa: E402

SEED = 1404
TAUS = np.round(np.arange(0.05, 0.96, 0.05), 2)


def kv(s):
    return dict(x.split("=", 1) for x in s.split(","))


def candidates(src, th, fd, ids, g):
    """-> DataFrame window_id, src, t0, t1, s (score / theta)."""
    rows = []
    for name, d in src.items():
        t = th[name] / 2
        if name == "yolo":
            Y = pd.read_csv(Path(d) / "pred_boxes.csv")
            Y = Y[(Y.folder == GROUPS[g]) & (Y.conf >= t)]
            for w, q in Y.groupby("window_id"):
                for a, b, c in nms([(x, y, z) for x, y, z in zip(q.t0.clip(0, 5), q.t1.clip(0, 5), q.conf)]):
                    rows.append((w, name, a, b, c / th[name]))
        else:
            P = np.load(Path(d) / f"P_{g}.npy")
            for w, p in zip(ids, P):
                for a, b, c in b60.intervals(p, t):
                    rows.append((w, name, a, b, c / th[name]))
    return pd.DataFrame(rows, columns=["window_id", "src", "t0", "t1", "s"])


def features(C, names, G):
    C = C.reset_index(drop=True)
    gi = {w: q for w, q in G.groupby("window_id")}
    F = np.zeros((len(C), len(names) + 6), np.float32); y = np.zeros(len(C), np.int8)
    for w, q in C.groupby("window_id"):
        iv = q[["t0", "t1"]].to_numpy(float); M = b60.tiou(iv, iv) >= 0.3
        same = q.src.to_numpy()[:, None] == q.src.to_numpy()[None]
        other = M & ~same
        s = q.s.to_numpy()
        for r, i in enumerate(q.index):
            F[i, names.index(q.src.iat[r])] = 1
            o = np.flatnonzero(other[r])
            F[i, len(names):] = [s[r], np.log(max(iv[r, 1] - iv[r, 0], 0.01)), min(iv[r, 0], 5 - iv[r, 1]),
                                 len(set(q.src.to_numpy()[o])), s[o].max() if len(o) else 0.0, len(q)]
        g = gi.get(w)
        if g is not None:
            y[q.index] = (b60.tiou(iv, g[["t0", "t1"]].to_numpy(float)) >= 0.3).any(1)
    return C, F, y


def select(C, p, ids):
    C = C.assign(p=p); out = {}
    for w, q in C.groupby("window_id"):
        out[w] = nms(list(zip(q.t0, q.t1, q.p)))
    return {w: out.get(w, []) for w in ids}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("feat"); ap.add_argument("out_fit"); ap.add_argument("out_main")
    ap.add_argument("--a"); ap.add_argument("--b"); ap.add_argument("--theta")
    a = ap.parse_args()
    fd = Path(a.feat); A, B = kv(a.a), kv(a.b)
    th = {k: float(json.load(open(Path(v) / "metrics.json"))["conf"]) for k, v in kv(a.theta).items()}
    names = sorted(A)
    print("thresholds (candidates at half):", th, flush=True)
    E = pd.read_csv(fd / "eval_boxes.csv")
    ids = {g: pd.read_csv(fd / f"ids_{g}.csv").window_id.to_numpy() for g in GROUPS}
    rec = pd.read_csv(fd / "ids_fit.csv").set_index("window_id").file
    D = {}
    for g in GROUPS:
        C = candidates(A if g == "fit" else B, th, fd, ids[g], g)
        D[g] = features(C, names, E[E.group == g])
        print(f"{g}: {len(C)} candidates, {D[g][2].mean():.3f} match a call", flush=True)
    C, X, y = D["fit"]
    pf = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, rec.reindex(C.window_id).to_numpy()):
        pf[te] = HistGradientBoostingClassifier(random_state=SEED).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    m = HistGradientBoostingClassifier(random_state=SEED).fit(X, y)
    P = {"fit": pf, **{g: m.predict_proba(D[g][1])[:, 1] for g in GROUPS if g != "fit"}}
    res, grid = {}, {}
    for tau in TAUS:
        iv = {w: [r for r in I if r[2] >= tau] for w, I in select(D["val"][0], P["val"], ids["val"]).items()}
        grid[float(tau)] = evaluate(iv, ids["val"], E[E.group == "val"])
        print(f"tau {tau}: val recall {grid[float(tau)]['rec_mean_recall']:.3f}  false/window {grid[float(tau)]['false_per_window']:.2f}", flush=True)
    ok = [t for t in grid if grid[t]["false_per_window"] <= 0.64]
    tau = min(ok) if ok else max(grid)
    rows_fit, rows_main = [], []
    for g in GROUPS:
        iv = {w: [r for r in I if r[2] >= tau] for w, I in select(D[g][0], P[g], ids[g]).items()}
        res[g] = evaluate(iv, ids[g], E[E.group == g])
        rr = [(w, GROUPS[g], x0, x1, 0.0, 16000.0, c) for w, I in iv.items() for x0, x1, c in I]
        (rows_fit if g == "fit" else rows_main).extend(rr)
        print(g, {k: round(v, 3) for k, v in res[g].items()}, flush=True)
    rv = res["val"]["rec_mean_recall"]
    gate = "PROCEED" if rv >= 0.5 else ("WEAK" if rv >= 0.3 else "STOP")
    cols = ["window_id", "folder", "t0", "t1", "f0", "f1", "conf"]
    for d, rows in [(a.out_fit, rows_fit), (a.out_main, rows_main)]:
        d = Path(d); d.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows, columns=cols).to_csv(d / "pred_boxes.csv", index=False)
        (d / "metrics.json").write_text(json.dumps({"conf": 0.0, "tau": float(tau), "gate": gate, "thresholds": th,
                                                    **res, "grid_val": grid}, indent=2, default=float))
    print(f"tau {tau}; GATE: {gate} (val rec-mean time recall {rv:.3f}); test {res['test']['rec_mean_recall']:.3f}, "
          f"Jharkhand {res['test_region']['rec_mean_recall']:.3f}, test false/window {res['test']['false_per_window']:.2f}", flush=True)


if __name__ == "__main__":
    main()
