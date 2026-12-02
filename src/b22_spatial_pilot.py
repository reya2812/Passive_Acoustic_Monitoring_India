"""Pilot 2 (doc 12): does keeping Perch's time-frequency grid help on overlapping calls?

Input : Perch's spatial_embedding, 16 time x 4 freq cells x 1536 (b19; the usual embedding is its mean).
        Each cell is reduced to D = 256 dims by PCA fitted on cells of 3,000 random train windows
        (train only); both heads below see the same reduced cells.
Heads (numpy, Adam, same loss, init, batch, schedule and early stopping; only the pooling differs):
  pooled    : z_j = mean_c (h_c . w_j) + b_j          = a linear head on the mean-pooled grid (control)
  attention : z_j = sum_c softmax_c(h_c . u_j) (h_c . w_j) + b_j
              per-species attention over the 64 cells (attention-MIL); u = 0 at init, so it starts as
              the pooled head and can only differ by learning where to look.
Loss  : Baseline A's balanced weighted BCE (positives and negatives each half the weight per species),
        L2 on all weights; L2 in {0.1, 0.3} and the epoch chosen on val cmAP.
Eval  : cmAP overall and per slice (slice positives vs all negatives of the split, as b12), test and
        test_region; paired bootstrap over recordings vs the pooled control and vs Baseline A.

Usage: python b22_spatial_pilot.py <repo_preprocessing_dir> <spatial_dir> <team_baselines_dir> <out_dir>
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).parent))
import b12_team_baselines as b12  # noqa: E402

D = 256
L2_GRID = [0.1, 0.3]
EPOCHS = 14
BATCH = 256
LR = 2e-3
N_BOOT = 500
SLICES = [("polyphony", "2"), ("polyphony", "3+"), ("cross_taxon", "True"), ("overlap_type", "time_only"),
          ("overlap_type", "time_freq"), ("polyphony", "1")]


def pack(spatial_dir, W, tr, out):
    """PCA-reduce every window's 64 cells to D dims, aligned with W. Cached in out/cells_pca.npy."""
    f_cells = out / "cells_pca.npy"
    if f_cells.exists():
        return np.load(f_cells, mmap_mode="r")
    pos = pd.Series(np.arange(len(W)), index=W["window_id"])
    parts = sorted(p for p in spatial_dir.glob("A_shard*_part*.npz") if not p.name.endswith(".tmp.npz"))
    rng = np.random.default_rng(1404)
    trs = set(W.loc[tr, "window_id"].to_numpy()[rng.choice(tr.sum(), 3000, replace=False)])
    samp = []
    for p in parts:
        z = np.load(p, allow_pickle=True)
        m = np.array([i in trs for i in z["ids"]])
        if m.any():
            samp.append(z["spatial"][m].reshape(-1, 1536).astype(np.float32))
    A = np.concatenate(samp); mu = A.mean(0)
    _, s, Vt = np.linalg.svd(A - mu, full_matrices=False)
    V = Vt[:D].T.astype(np.float32)
    var = float((s[:D] ** 2).sum() / (s ** 2).sum())
    print(f"PCA on {len(A)} train cells: {D} dims keep {var:.3f} of variance", flush=True)
    C = np.lib.format.open_memmap(out / "cells_pca.tmp.npy", mode="w+", dtype=np.float16, shape=(len(W), 64, D))
    seen = np.zeros(len(W), bool)
    for p in parts:
        z = np.load(p, allow_pickle=True)
        r = pos[z["ids"]].to_numpy()
        x = z["spatial"].reshape(len(r), 64, 1536).astype(np.float32)
        C[r] = ((x - mu) @ V).astype(np.float16); seen[r] = True
    assert seen.all(), f"{(~seen).sum()} windows missing spatial features"
    C.flush(); del C
    (out / "cells_pca.tmp.npy").rename(f_cells)
    np.savez(out / "pca.npz", mu=mu, V=V, var_kept=var)
    return np.load(f_cells, mmap_mode="r")


class Head:
    def __init__(self, K, attention, l2, seed=1404):
        self.att, self.l2 = attention, l2
        self.Wm = np.zeros((D, K), np.float32); self.U = np.zeros((D, K), np.float32); self.b = np.zeros(K, np.float32)
        self.m = {k: np.zeros_like(v) for k, v in self.params().items()}; self.v = {k: np.zeros_like(v) for k, v in self.params().items()}
        self.t = 0

    def params(self):
        p = {"Wm": self.Wm, "b": self.b}
        if self.att:
            p["U"] = self.U
        return p

    def forward(self, h):
        S = h @ self.Wm                                   # [B,64,K]
        if self.att:
            E = h @ self.U; E -= E.max(1, keepdims=True); A = np.exp(E); A /= A.sum(1, keepdims=True)
        else:
            A = np.full_like(S, 1 / S.shape[1])
        z = (A * S).sum(1) + self.b
        return z, S, A

    def predict(self, C, rows, bs=1024):
        return np.concatenate([self.forward(C[rows[i:i + bs]].astype(np.float32))[0] for i in range(0, len(rows), bs)])

    def step(self, h, y, wpos, wneg, n_total):
        z, S, A = self.forward(h)
        p = expit(z)
        w = np.where(y == 1, wpos, wneg)                  # balanced per-class weights, scaled to the full set
        g = (w * (p - y) / len(h)).astype(np.float32)   # d(minibatch estimate of the full objective)/dz, [B,K]
        dS = g[:, None, :] * A
        hf = h.reshape(-1, D)
        grads = {"Wm": hf.T @ dS.reshape(-1, dS.shape[2]) + self.l2 * self.Wm,
                 "b": g.sum(0)}
        if self.att:
            dE = g[:, None, :] * A * (S - z[:, None, :] + self.b)   # z - b = sum A S
            grads["U"] = hf.T @ dE.reshape(-1, dE.shape[2]) + self.l2 * self.U
        self.last_grads = grads
        if getattr(self, "no_update", False):
            return
        self.t += 1
        for k, P in self.params().items():
            gk = grads[k]
            self.m[k] = 0.9 * self.m[k] + 0.1 * gk; self.v[k] = 0.999 * self.v[k] + 0.001 * gk * gk
            mh = self.m[k] / (1 - 0.9 ** self.t); vh = self.v[k] / (1 - 0.999 ** self.t)
            P -= (LR * mh / (np.sqrt(vh) + 1e-8)).astype(np.float32)


def train(C, Y, tr, va, attention, l2, log):
    rows = np.flatnonzero(tr); K = Y.shape[1]
    npos = Y[tr].sum(0).astype(np.float32); nneg = len(rows) - npos
    # each class: positives and negatives each carry half of the loss (as Baseline A); x len(rows) so that
    # a minibatch mean is an unbiased estimate of the full objective
    wpos = np.where(npos > 0, 0.5 * len(rows) / np.maximum(npos, 1), 0).astype(np.float32)
    wneg = np.where(npos > 0, 0.5 * len(rows) / np.maximum(nneg, 1), 0).astype(np.float32)
    h = Head(K, attention, l2)
    rng = np.random.default_rng(1404)
    vrows = np.flatnonzero(va)
    best, hist = (-1, None, -1), []
    for ep in range(EPOCHS):
        t0 = time.time()
        perm = rng.permutation(rows)
        for i in range(0, len(perm), BATCH):
            bi = np.sort(perm[i:i + BATCH])
            h.step(C[bi].astype(np.float32), Y[bi].astype(np.float32), wpos, wneg, len(rows))
        v = b12.cmap(h.predict(C, vrows), Y[vrows])[0]
        hist.append(round(v, 4))
        log(f"{'att' if attention else 'pool'} l2={l2} epoch {ep} val cmAP {v:.4f} ({time.time() - t0:.0f}s)")
        if v > best[0]:
            best = (v, {k: p.copy() for k, p in h.params().items()}, ep)
        elif ep - best[2] >= 3:
            break
    for k, p in best[1].items():
        getattr(h, k)[...] = p
    return h, best[0], best[2], hist


def slice_mask(Wm, Y, col, val):
    vals = Wm["polyphony"].fillna(0).astype(int).clip(upper=3).map({0: "0", 1: "1", 2: "2", 3: "3+"}) if col == "polyphony" \
        else Wm[col].astype(str)
    m = (vals == val).to_numpy()
    Yp = Y * m[:, None]
    keep = (Y == 0) | (Yp == 1)
    return Yp, keep


def cmap_keep(S, Y, K, w=None):
    v = []
    for j in range(Y.shape[1]):
        k = K[:, j] if w is None else K[:, j] & (w > 0)
        y = Y[k, j]
        if 0 < y.sum() < len(y):
            v.append(average_precision_score(y, S[k, j], sample_weight=None if w is None else w[k]))
    return float(np.mean(v)) if v else np.nan


def boot(Sa, Sb, Y, K, files, rng):
    uf, inv = np.unique(files, return_inverse=True); o = []
    for _ in range(N_BOOT):
        w = np.bincount(rng.integers(len(uf), size=len(uf)), minlength=len(uf))[inv].astype(float)
        o.append(cmap_keep(Sb, Y, K, w) - cmap_keep(Sa, Y, K, w))
    o = np.array(o)
    return {"diff": cmap_keep(Sb, Y, K) - cmap_keep(Sa, Y, K),
            "ci95": [float(np.nanpercentile(o, 2.5)), float(np.nanpercentile(o, 97.5))], "P>0": float(np.mean(o > 0))}


def main(repo, spatial_dir, base, out):
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "run.log", "a")
    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()
    W, Y, vocab = b12.load_windows(repo)
    sp = {s: (W["split"] == s).to_numpy() for s in b12.SPLITS}
    tr, va = sp["train"], sp["val"]
    C = pack(spatial_dir, W, tr, out)
    files = W["file"].to_numpy()
    st = np.load(base / "scores.npz")
    assert (st["window_id"] == W["window_id"].to_numpy().astype(str)).all()
    SA = st["A"].astype(np.float32)

    res = {"setup": {"D": D, "l2_grid": L2_GRID, "epochs_max": EPOCHS, "batch": BATCH, "lr": LR}, "tune": {}}
    S_prev = None
    models = {}
    for att in [False, True]:
        name = "attention" if att else "pooled"
        best = None
        for l2 in L2_GRID:
            h, v, ep, hist = train(C, Y, tr, va, att, l2, log)
            res["tune"][f"{name}_l2_{l2}"] = {"val_cmAP": v, "best_epoch": ep, "curve": hist}
            if best is None or v > best[1]:
                best = (h, v, l2)
        models[name] = best[0]; res["setup"][f"{name}_l2"] = best[2]
        np.savez(out / f"head_{name}.npz", **best[0].params())
    allrows = np.arange(len(W))
    S = {"A": SA, **{k: m.predict(C, allrows) for k, m in models.items()}}
    np.savez_compressed(out / "scores.npz", **{k: v.astype(np.float32) for k, v in S.items() if k != "A"},
                        window_id=W["window_id"].to_numpy().astype(str))

    rng = np.random.default_rng(1404)
    for s in ["val", "test", "test_region"]:
        m = sp[s]; Wm = W[m].reset_index(drop=True); Ym = Y[m]
        res[s] = {}
        for k, Sx in S.items():
            r = {"cmAP": b12.cmap(Sx[m], Ym)[0]}
            for col, val in SLICES:
                Yp, K = slice_mask(Wm, Ym, col, val)
                r[f"{col}={val}"] = cmap_keep(Sx[m], Yp, K)
            res[s][k] = r
        log(f"{s}: " + " | ".join(f"{k} " + ", ".join(f"{a} {b:.3f}" for a, b in r.items()) for k, r in res[s].items()))
        if s == "val":
            continue
        for a, bname in [("pooled", "attention"), ("A", "attention"), ("A", "pooled")]:
            key = f"{bname}_minus_{a}"
            res[s][key] = {"cmAP": boot(S[a][m], S[bname][m], Ym, np.ones_like(Ym, bool), files[m], rng)}
            for col, val in SLICES[:3]:
                Yp, K = slice_mask(Wm, Ym, col, val)
                res[s][key][f"{col}={val}"] = boot(S[a][m], S[bname][m], Yp, K, files[m], rng)
            log(f"{s} {key}: " + json.dumps({k: [round(v['diff'], 3), [round(x, 3) for x in v['ci95']]] for k, v in res[s][key].items()}))
    (out / "metrics.json").write_text(json.dumps(res, indent=2, default=float))
    log("DONE")


if __name__ == "__main__":
    # optional 5th arg: JSON overrides, e.g. '{"LR": 5e-4, "L2_GRID": [1.0, 3.0], "EPOCHS": 20}' (post-hoc check)
    if len(sys.argv) > 5:
        for k_, v_ in json.loads(sys.argv[5]).items():
            globals()[k_] = v_
    main(*(Path(a) for a in sys.argv[1:5]))
