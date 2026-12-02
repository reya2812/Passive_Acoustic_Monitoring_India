"""Doc 54 test 1: call-timing training data from other sites (public, CC BY 4.0, Cornell Lab fully-annotated
soundscapes on Zenodo: Peru 7079124, Hawai'i 7078499, Sierra Nevada 7050014, southern Sierra Nevada 7525805).

Each recording is cut into 5 s windows (hop 5 s; the last partial window dropped). Features are exactly b58's
(64-band log-mel, 10 ms hop, 501 frames, band median removed, /10). Frame label = 1 if any annotated box covers the
frame centre (any species, including unidentified "????"). Same pool rule as b59 training: all windows with calls +
an equal number of empty windows (seed 1404); the pool is then capped at 40,000 windows (seed 1404).
Training only: our val / test / Jharkhand are untouched and no external window is ever used for evaluation.

Writes <out>/X_ext.npy, Y_ext.npy, ids_ext.csv (window_id, file = site/recording).

Usage: python b75_ext_sites.py <ext_root> <out_dir> [--workers 32]
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).parent))
from b58_sed_features import feats, NF, HOP, SR  # noqa: E402

SITES = ["peru", "hawaii", "sierra", "ssierra"]
CAP, SEED = 40000, 1404


def col(df, *keys):
    for c in df.columns:
        if all(k.lower() in c.lower() for k in keys):
            return c
    raise KeyError(keys)


def plan(root, sites):
    """-> list of (site, path, n_windows, boxes array)."""
    out = []
    for s in sites:
        A = pd.read_csv(root / s / "annotations.csv")
        fn, t0, t1 = col(A, "file"), col(A, "start"), col(A, "end")
        audio = {p.name: p for p in (root / s).rglob("*") if p.suffix.lower() in (".flac", ".wav", ".mp3", ".ogg")}
        for name, p in audio.items():
            n = int(sf.info(str(p)).duration // 5)
            b = A[A[fn] == name][[t0, t1]].to_numpy(float)
            out.append((s, p, n, b))
        print(f"{s}: {len(audio)} recordings, {len(A)} boxes", flush=True)
    return out


def labels(n, b):
    tc = np.arange(NF) * HOP / SR
    Y = np.zeros((n, NF), np.uint8)
    for t0, t1 in b:
        for k in range(max(0, int(t0 // 5)), min(n, int(t1 // 5) + 1)):
            Y[k, (tc + 5 * k >= t0) & (tc + 5 * k <= t1)] = 1
    return Y


def job(args):
    p, ks = args
    x, sr = sf.read(str(p), dtype="float32", always_2d=True)
    x = x.mean(1)
    if sr != SR:
        from math import gcd
        g = gcd(int(sr), SR); x = resample_poly(x, SR // g, int(sr) // g).astype(np.float32)
    return [feats(x[k * 5 * SR:(k + 1) * 5 * SR]) for k in ks]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root"); ap.add_argument("out"); ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--sites", default=",".join(SITES))  # doc 54 amendment 2: only fully downloaded sites
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    P = plan(root, a.sites.split(","))
    rows, Ys = [], []
    for i, (s, p, n, b) in enumerate(P):
        Y = labels(n, b); Ys.append(Y)
        rows += [(i, k, Y[k].max() > 0) for k in range(n)]
    R = pd.DataFrame(rows, columns=["rec", "k", "has"])
    has, emp = np.flatnonzero(R.has), np.flatnonzero(~R.has)
    keep = np.concatenate([has, rng.permutation(emp)[:len(has)]])
    keep = np.sort(rng.permutation(keep)[:CAP])
    R = R.iloc[keep]
    print(f"{len(P)} recordings, {len(rows)} windows; pool {len(R)} ({R.has.mean():.2f} with calls)", flush=True)
    tasks = [(P[r][1], g.k.tolist()) for r, g in R.groupby("rec")]
    X = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for (r, g), res in zip(R.groupby("rec"), ex.map(job, tasks, chunksize=1)):
            for k, f in zip(g.k, res):
                X[(r, k)] = f
    order = list(zip(R.rec, R.k))
    np.save(out / "X_ext.npy", np.stack([X[o] for o in order]))
    np.save(out / "Y_ext.npy", np.stack([Ys[r][k] for r, k in order]))
    pd.DataFrame({"window_id": [f"{P[r][0]}/{P[r][1].stem}_{k * 5:05d}" for r, k in order],
                  "file": [f"{P[r][0]}/{P[r][1].stem}" for r, _ in order]}).to_csv(out / "ids_ext.csv", index=False)
    Y = np.stack([Ys[r][k] for r, k in order])
    print(f"wrote {len(order)} windows, frame pos rate {Y.mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
