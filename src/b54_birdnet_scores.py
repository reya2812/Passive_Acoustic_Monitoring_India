"""Doc 36 (bird specialist branch): BirdNET v2.4 (global 6K, FP32 TFLite) scores on every 5 s window.

Each window is resampled 32 -> 48 kHz; three 3 s segments (starts 0, 1, 2 s); BirdNET logits, max over segments.
Mapped to our vocab by scientific name (first two words of species_name == BirdNET label's scientific part); other
species NaN. Saved in b41 format (ids, Pmax = Pmean = mapped logits, float16) as kind "BN" so b47 can load it.
Windows: val / test / test_region + the fusion-fitting half of train (b41.window_subset).

Usage: python b54_birdnet_scores.py <repo> <birdnet_model_dir> <out_dir> --shard k/n
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).parent))
SR, SR_BN, SEG, PART = 32000, 48000, 144000, 500


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo"); ap.add_argument("model_dir"); ap.add_argument("out"); ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    repo = Path(a.repo).resolve(); sys.path.insert(0, str(repo))
    from pam.common import load_mono_32k, cut_window
    from ai_edge_litert.interpreter import Interpreter
    import b12_team_baselines as b12
    from b41_split_scores import window_subset
    md = Path(a.model_dir)
    it = Interpreter(model_path=str(md / "BirdNET_GLOBAL_6K_V2.4_Model_FP32.tflite"), num_threads=1)
    it.allocate_tensors()
    inp, outp = it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]
    labels = [l.strip().split("_")[0] for l in open(md / "BirdNET_GLOBAL_6K_V2.4_Labels.txt")]
    li = {n: i for i, n in enumerate(labels)}
    W, _, vocab = b12.load_windows(repo)
    sci = vocab["species_name"].str.split().str[:2].str.join(" ")
    col = np.array([li.get(n, -1) if t == "Aves" else -1 for n, t in zip(sci, vocab["taxon_class"])])
    mapped = np.flatnonzero(col >= 0)
    S = window_subset(W)
    k, n = map(int, a.shard.split("/"))
    files = sorted(S.cache_path.unique())[k::n]
    S = S[S.cache_path.isin(files)]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if k == 0:
        print(f"{len(mapped)} vocab species mapped to BirdNET labels", flush=True)
    done = set()
    for f in out.glob(f"BN_shard{k}_part*.npz"):
        done.update(np.load(f)["ids"].tolist())
    part = len(list(out.glob(f"BN_shard{k}_part*.npz")))
    buf = {"ids": [], "P": []}

    def flush():
        nonlocal part
        if buf["ids"]:
            P = np.stack(buf["P"]).astype(np.float16)
            np.savez(out / f"BN_shard{k}_part{part:04d}.npz", ids=np.array(buf["ids"]), Pmax=P, Pmean=P)
            part += 1; buf["ids"].clear(); buf["P"].clear()

    t0, cnt = time.time(), 0
    todo = int((~S.window_id.isin(done)).sum())
    for cp, g in S.groupby("cache_path"):
        g = g[~g.window_id.isin(done)]
        if g.empty:
            continue
        x, _ = load_mono_32k(Path(cp))
        for wid, st in zip(g.window_id, g.start_s):
            w = resample_poly(cut_window(x, SR, st, 5.0).astype(np.float64), 3, 2).astype(np.float32)
            w = np.pad(w, (0, max(0, 5 * SR_BN - len(w))))
            L = None
            for s0 in (0, SR_BN, 2 * SR_BN):
                it.set_tensor(inp, w[s0:s0 + SEG][None]); it.invoke()
                o = it.get_tensor(outp)[0]
                L = o if L is None else np.maximum(L, o)
            row = np.full(len(vocab), np.nan, np.float32); row[mapped] = L[col[mapped]]
            buf["ids"].append(wid); buf["P"].append(row); cnt += 1
            if len(buf["ids"]) >= PART:
                flush()
                el = time.time() - t0
                print(f"[BN {k}/{n}] {cnt}/{todo}, {el / 60:.1f} min, eta {el / cnt * (todo - cnt) / 60:.0f} min", flush=True)
    flush()
    print(f"[BN {k}/{n}] DONE {cnt}", flush=True)


if __name__ == "__main__":
    main()
