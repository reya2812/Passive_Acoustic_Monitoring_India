"""Doc 42 stage 2: log-mel features + frame labels for the time-only call detector (all windows of all splits).

Features: 64-band log-mel (n_fft 1024, hop 320 = 10 ms, 501 centred frames, 50 Hz - 16 kHz), each band minus its
median over time, /10, float16. Frame labels: 1 if any call-level box (any taxon, window_boxes.csv ∩ call-level set)
covers the frame centre (i * 10 ms). Groups: det (train recordings NOT in b41.window_subset), fit (train recordings in
it), val, test, test_region. Also writes eval_boxes.csv (call-level boxes in val / test / test_region / fit windows,
window-relative, clipped to [0, 5]).

Usage: python b58_sed_features.py <repo> <call_level.csv> <out_dir> [--workers 32]
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
SR, NFFT, HOP, NF, NMEL, FMIN, FMAX = 32000, 1024, 320, 501, 64, 50.0, 16000.0


def mel_fb():
    m = lambda f: 2595 * np.log10(1 + f / 700.0)
    im = lambda x: 700 * (10 ** (x / 2595.0) - 1)
    edges = im(np.linspace(m(FMIN), m(FMAX), NMEL + 2))
    fr = np.linspace(0, SR / 2, NFFT // 2 + 1)
    F = np.zeros((NMEL, len(fr)), np.float32)
    for i in range(NMEL):
        lo, c, hi = edges[i:i + 3]
        F[i] = np.clip(np.minimum((fr - lo) / (c - lo), (hi - fr) / (hi - c)), 0, None)
    return F


FB = mel_fb()
WIN = np.hanning(NFFT).astype(np.float32)


def feats(w):
    w = np.pad(w.astype(np.float32), (NFFT // 2, NFFT // 2 + HOP))
    idx = np.arange(NF)[:, None] * HOP + np.arange(NFFT)[None]
    S = np.abs(np.fft.rfft(w[idx] * WIN, axis=1)) ** 2              # [501, 513]
    L = 10 * np.log10(FB @ S.T + 1e-10)                              # [64, 501]
    return ((L - np.median(L, axis=1, keepdims=True)) / 10.0).astype(np.float16)


def job(args):
    repo, cp, rows = args
    sys.path.insert(0, str(repo))
    from pam.common import load_mono_32k, cut_window
    x, _ = load_mono_32k(Path(cp))
    return [(wid, feats(cut_window(x, SR, st, 5.0))) for wid, st in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo"); ap.add_argument("calls"); ap.add_argument("out"); ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    repo = Path(a.repo).resolve(); sys.path.insert(0, str(repo))
    import b12_team_baselines as b12
    from b41_split_scores import window_subset
    W, _, _ = b12.load_windows(repo)
    fit_files = set(window_subset(W).query("split == 'train'").file)
    W = W.assign(group=np.where(W.split != "train", W.split, np.where(W.file.isin(fit_files), "fit", "det")))
    B = pd.read_csv(repo / "data/processed/window_boxes.csv", usecols=["window_id", "box_id", "t0", "t1", "taxon_class"])
    C = pd.read_csv(a.calls, usecols=["box_id"])
    B = B.merge(C, on="box_id")                                          # call-level only (outer bouts removed)
    B = B.assign(t0=B.t0.clip(0, 5), t1=B.t1.clip(0, 5)); B = B[B.t1 > B.t0]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    B.merge(W[["window_id", "file", "group"]], on="window_id").to_csv(out / "eval_boxes.csv", index=False)
    bx = {w: g[["t0", "t1"]].to_numpy() for w, g in B.groupby("window_id")}
    tc = np.arange(NF) * HOP / SR
    tasks = [(str(repo), cp, list(zip(g.window_id, g.start_s))) for cp, g in W.groupby("cache_path")]
    F = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for i, res in enumerate(ex.map(job, tasks, chunksize=2)):
            F.update(res)
            if i % 200 == 0:
                print(f"{i}/{len(tasks)} recordings", flush=True)
    for g, Wg in W.groupby("group"):
        ids = Wg.window_id.to_numpy()
        X = np.stack([F[w] for w in ids])
        Y = np.zeros((len(ids), NF), np.uint8)
        for i, w in enumerate(ids):
            for t0, t1 in bx.get(w, []):
                Y[i, (tc >= t0) & (tc <= t1)] = 1
        np.save(out / f"X_{g}.npy", X); np.save(out / f"Y_{g}.npy", Y)
        pd.DataFrame({"window_id": ids, "file": Wg.file.to_numpy()}).to_csv(out / f"ids_{g}.csv", index=False)
        print(f"{g}: {len(ids)} windows, {(Y.max(1) > 0).mean():.3f} with calls, frame pos rate {Y.mean():.3f}", flush=True)
    print("DONE")


if __name__ == "__main__":
    main()
