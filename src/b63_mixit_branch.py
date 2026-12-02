"""Doc 44 test 2: bird MixIT (8 sources) branch with the paper's noise-channel filter.

Per window: 32 -> 22.05 kHz -> MixIT -> 8 channels back to 32 kHz (b43 wrapper). Noise channel if
  silent:    RMS < mixture RMS - 25 dB
  broadband: mean spectral flatness > 0.4 (STFT 1024 / hop 320)
  tonal:     >= 50% of energy in one 250 Hz band AND that band holds the loudest bin in >= 90% of frames
Perch (vocab-mapped logits) on every channel. Saves two kinds in b41 format:
  MX  = max / mean over all 8 channels
  MXF = max / mean over active channels (NaN if none -> b47 falls back to P)
plus a per-window noise summary (counts of silent / broadband / tonal / active channels).
Windows: b41.window_subset (val / test / test_region + fusion half of train).

Usage: python b63_mixit_branch.py <repo> <name_map.csv> <mixit_dir> <out_dir> --shard k/n [--threads 2]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
SR, N, PART = 32000, 160000, 300
NFFT, HOP = 1024, 320
SIL_DB, FLAT, TONAL_E, TONAL_F, BAND = 25.0, 0.4, 0.5, 0.9, 250.0


def classify(ch, mix):
    """0 active, 1 silent, 2 broadband, 3 tonal."""
    rms = np.sqrt(np.mean(ch ** 2)) + 1e-12; mrms = np.sqrt(np.mean(mix ** 2)) + 1e-12
    if 20 * np.log10(rms / mrms) < -SIL_DB:
        return 1
    idx = np.arange(0, len(ch) - NFFT, HOP)[:, None] + np.arange(NFFT)[None]
    P = np.abs(np.fft.rfft(ch[idx] * np.hanning(NFFT), axis=1)) ** 2 + 1e-20     # [frames, 513]
    flat = np.exp(np.mean(np.log(P), 1)) / np.mean(P, 1)
    if flat.mean() > FLAT:
        return 2
    fr = np.fft.rfftfreq(NFFT, 1 / SR); b = (fr // BAND).astype(int)
    E = np.zeros((P.shape[0], b.max() + 1)); np.add.at(E.T, b, P.T)               # [frames, bands]
    tot = E.sum(0); top = tot.argmax()
    if tot[top] / tot.sum() >= TONAL_E and (E.argmax(1) == top).mean() >= TONAL_F:
        return 3
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo"); ap.add_argument("name_map"); ap.add_argument("mixit"); ap.add_argument("out")
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    repo = Path(a.repo).resolve(); sys.path.insert(0, str(repo))
    from pam.common import load_config, perch_normalize, load_mono_32k, cut_window
    import onnxruntime as ort
    import b12_team_baselines as b12
    from b41_split_scores import window_subset
    from b43_mixit_s0 import MixIT
    cfg = load_config(str(repo / "config.yaml"))
    so = ort.SessionOptions(); so.intra_op_num_threads = a.threads; so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(repo / cfg["paths"]["perch_onnx"]), so, providers=["CPUExecutionProvider"])
    sep = MixIT(a.mixit, threads=a.threads)
    W, _, vocab = b12.load_windows(repo)
    nm = pd.read_csv(a.name_map, dtype={"perch_idx": str}); pidx = dict(zip(nm["class_key"], nm["perch_idx"].fillna("")))
    groups = [[int(i) for i in pidx.get(k, "").split("|") if i] for k in vocab["species_key"]]
    S = window_subset(W)
    k, n = map(int, a.shard.split("/"))
    files = sorted(S.cache_path.unique())[k::n]; S = S[S.cache_path.isin(files)]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    done = set()
    for f in out.glob(f"MXF_shard{k}_part*.npz"):
        done.update(np.load(f)["ids"].tolist())
    part = len(list(out.glob(f"MXF_shard{k}_part*.npz")))

    def mapped(L):
        P = np.full((L.shape[0], len(groups)), np.nan, np.float32)
        for j, g in enumerate(groups):
            if g:
                P[:, j] = L[:, g].max(1)
        return P

    buf = {"ids": [], "mx": [], "mn": [], "fx": [], "fn": [], "cls": []}

    def flush():
        nonlocal part
        if buf["ids"]:
            ids = np.array(buf["ids"]); f16 = lambda v: np.stack(v).astype(np.float16)
            np.savez(out / f"MX_shard{k}_part{part:04d}.npz", ids=ids, Pmax=f16(buf["mx"]), Pmean=f16(buf["mn"]))
            np.savez(out / f"MXF_shard{k}_part{part:04d}.npz", ids=ids, Pmax=f16(buf["fx"]), Pmean=f16(buf["fn"]),
                     cls=np.stack(buf["cls"]).astype(np.int8))
            part += 1
            for v in buf.values():
                v.clear()

    t0, cnt, todo = time.time(), 0, int((~S.window_id.isin(done)).sum())
    for cp, g in S.groupby("cache_path"):
        g = g[~g.window_id.isin(done)]
        if g.empty:
            continue
        x, _ = load_mono_32k(Path(cp))
        for wid, st in zip(g.window_id, g.start_s):
            w = cut_window(x, SR, st, 5.0).astype(np.float32)
            chs = sep.separate(w)
            cls = np.array([classify(c, w) for c in chs])
            P = mapped(sess.run(["label"], {"inputs": np.stack([perch_normalize(c) for c in chs])})[0])
            act = cls == 0
            buf["ids"].append(wid); buf["mx"].append(P.max(0)); buf["mn"].append(P.mean(0)); buf["cls"].append(cls)
            nanrow = np.full(P.shape[1], np.nan, np.float32)
            buf["fx"].append(P[act].max(0) if act.any() else nanrow); buf["fn"].append(P[act].mean(0) if act.any() else nanrow)
            cnt += 1
            if len(buf["ids"]) >= PART:
                flush(); el = time.time() - t0
                print(f"[MX {k}/{n}] {cnt}/{todo}, {el / 60:.1f} min, eta {el / cnt * (todo - cnt) / 60:.0f} min", flush=True)
    flush()
    print(f"[MX {k}/{n}] DONE {cnt} windows", flush=True)


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    main()
