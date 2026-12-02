"""Doc 27: Perch scores on split versions of each 5 s window (FB = 4 frequency bands, TP = 3 time pieces,
MX = 8 bird-MixIT channels). Saves, per window, Pmax and Pmean over pieces of the vocab-mapped Perch logits
(mapping exactly as the saved Perch_logits: max over the Perch classes mapped to each species).

Windows: all val / test / test_region + all windows of 50% of train recordings (seed 1404).
Sharded + resumable: out_dir/<TYPE>_shard<k>_part<j>.npz (ids, Pmax, Pmean as float16).

Usage: python b41_split_scores.py <repo> <name_map.csv> <out_dir> FB|TP|MX --shard k/n [--threads 2] [--mixit DIR]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, str(Path(__file__).parent))
SR, N, SEED, PART = 32000, 160000, 1404, 500
BANDS = [(60, 2000), (2000, 4000), (4000, 8000), (8000, 15900)]
SOS = [butter(4, b, btype="band", fs=SR, output="sos") for b in BANDS]


def window_subset(W):
    tr_files = np.array(sorted(W.loc[W.split == "train", "file"].unique()))
    rng = np.random.default_rng(SEED)
    keep = set(rng.choice(tr_files, size=len(tr_files) // 2, replace=False))
    m = W.split.isin(["val", "test", "test_region"]) | (W.split.eq("train") & W.file.isin(keep))
    return W[m]


def split_fb(w):
    return [sosfiltfilt(s, w).astype(np.float32) for s in SOS]


def split_tp(w):
    out = []
    for st in (0.0, 1.25, 2.5):
        seg = w[int(st * SR):int((st + 2.5) * SR)]
        x = np.zeros(N, np.float32); o = (N - len(seg)) // 2; x[o:o + len(seg)] = seg
        out.append(x)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo"); ap.add_argument("name_map"); ap.add_argument("out"); ap.add_argument("kind")
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--mixit", default=None); ap.add_argument("--splits", default=None)
    a = ap.parse_args()
    repo = Path(a.repo).resolve(); sys.path.insert(0, str(repo))
    from pam.common import load_config, perch_normalize, load_mono_32k, cut_window
    import onnxruntime as ort
    import b12_team_baselines as b12
    cfg = load_config(str(repo / "config.yaml"))
    so = ort.SessionOptions(); so.intra_op_num_threads = a.threads; so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(repo / cfg["paths"]["perch_onnx"]), so, providers=["CPUExecutionProvider"])
    W, _, vocab = b12.load_windows(repo)
    nm = pd.read_csv(a.name_map, dtype={"perch_idx": str})
    pidx = dict(zip(nm["class_key"], nm["perch_idx"].fillna("")))
    groups = [[int(i) for i in pidx.get(k, "").split("|") if i] for k in vocab["species_key"]]
    S = window_subset(W)
    if a.splits:
        S = S[S.split.isin(a.splits.split(","))]
    k, n = map(int, a.shard.split("/"))
    files = sorted(S.cache_path.unique())[k::n]
    S = S[S.cache_path.isin(files)]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    done = set()
    for f in out.glob(f"{a.kind}_shard{k}_part*.npz"):
        done.update(np.load(f)["ids"].tolist())
    part = len(list(out.glob(f"{a.kind}_shard{k}_part*.npz")))
    if a.kind == "MX":
        from b43_mixit_s0 import MixIT
        sep = MixIT(a.mixit, threads=a.threads)
        splitter = sep.separate
    else:
        splitter = split_fb if a.kind == "FB" else split_tp

    def mapped(L):
        P = np.full((L.shape[0], len(groups)), np.nan, np.float32)
        for j, g in enumerate(groups):
            if g:
                P[:, j] = L[:, g].max(1)
        return P

    buf = {"ids": [], "Pmax": [], "Pmean": []}

    def flush():
        nonlocal part
        if buf["ids"]:
            np.savez(out / f"{a.kind}_shard{k}_part{part:04d}.npz", ids=np.array(buf["ids"]),
                     Pmax=np.stack(buf["Pmax"]).astype(np.float16), Pmean=np.stack(buf["Pmean"]).astype(np.float16))
            part += 1
            for v in buf.values():
                v.clear()

    t0, cnt, todo = time.time(), 0, (~S.window_id.isin(done)).sum()
    for cp, g in S.groupby("cache_path"):
        g = g[~g.window_id.isin(done)]
        if g.empty:
            continue
        x, _ = load_mono_32k(Path(cp))
        for wid, st in zip(g.window_id, g.start_s):
            pieces = splitter(cut_window(x, SR, st, 5.0))
            X = np.stack([perch_normalize(p) for p in pieces])
            L = sess.run(["label"], {"inputs": X})[0]
            P = mapped(L)
            buf["ids"].append(wid); buf["Pmax"].append(np.nanmax(P, 0) if len(P) else P)
            buf["Pmean"].append(np.nanmean(P, 0))
            cnt += 1
            if len(buf["ids"]) >= PART:
                flush()
                el = time.time() - t0
                print(f"[{a.kind} {k}/{n}] {cnt}/{todo} windows, {el / 60:.1f} min, eta {el / cnt * (todo - cnt) / 60:.0f} min",
                      flush=True)
    flush()
    print(f"[{a.kind} {k}/{n}] DONE {cnt} windows", flush=True)


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    main()
