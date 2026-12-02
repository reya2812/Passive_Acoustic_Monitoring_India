"""Doc 54 test 3: BirdNET as a zero-shot call-timing detector (frame scores for b60).

BirdNET v2.4 (global 6K, FP32 TFLite) is trained on audio from many sites, so it may transfer to new recordings better
than our own detectors. It only scores 3 s segments, so timing comes from many overlapping segments:
  - segment centres on a global 0.25 s grid along each recording; a segment covers [c - 1.5, c + 1.5] s and is used
    only if it lies fully inside the recording;
  - segment score = max sigmoid over all BirdNET animal labels (all labels except Engine, Environmental, Fireworks,
    Gun, Human non-vocal, Human vocal, Human whistle, Noise, Power tools, Siren);
  - frame score at time t (10 ms frames, 501 per 5 s window, as b58) =
        MIN   over segments covering t  (a call at t lights up every segment that covers it; frames away from the
               call are covered by at least one segment that misses it)  -> P_{g}.npy in <out>/min
        MEAN  over segments covering t                                   -> P_{g}.npy in <out>/mean
    frames covered by no valid segment get 0.
MIN vs MEAN is chosen on val only (b60 F1), see doc 54.
Windows: data/sed_feats/ids_{fit,val,test,test_region}.csv, audio via the team repo (read-only).

Usage: python b73_birdnet_activity.py <repo> <birdnet_model_dir> <sed_feats_dir> <out_dir> --shard k/n
       python b73_birdnet_activity.py <repo> <birdnet_model_dir> <sed_feats_dir> <out_dir> --merge n
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).parent))
SR, SR_BN, HOP, HALF, NF, DT = 32000, 48000, 0.25, 1.5, 501, 0.01
GROUPS = ["fit", "val", "test", "test_region"]
DROP = {"Engine", "Environmental", "Fireworks", "Gun", "Human non-vocal", "Human vocal", "Human whistle", "Noise",
        "Power tools", "Siren"}


def windows(repo, fd):
    import b12_team_baselines as b12
    W, _, _ = b12.load_windows(repo)
    ids = pd.concat([pd.read_csv(fd / f"ids_{g}.csv").assign(group=g) for g in GROUPS])
    return ids.merge(W[["window_id", "cache_path", "start_s"]], on="window_id", how="left")


def run_shard(a, repo, fd, out):
    from pam.common import load_mono_32k
    from ai_edge_litert.interpreter import Interpreter
    md = Path(a.model_dir)
    it = Interpreter(model_path=str(md / "BirdNET_GLOBAL_6K_V2.4_Model_FP32.tflite"), num_threads=1)
    it.allocate_tensors()
    inp, outp = it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]
    labels = [l.strip().split("_")[-1] for l in open(md / "BirdNET_GLOBAL_6K_V2.4_Labels.txt")]
    keep = np.array([l not in DROP for l in labels])
    S = windows(repo, fd)
    k, n = map(int, a.shard.split("/"))
    files = sorted(S.cache_path.dropna().unique())[k::n]
    S = S[S.cache_path.isin(files)]
    dst = out / f"act_shard{k}.npz"
    if dst.exists():
        print("shard done already", flush=True); return
    ids, Pmin, Pmean = [], [], []
    t0 = time.time()
    tf = np.arange(NF) * DT
    for i, (cp, g) in enumerate(S.groupby("cache_path")):
        x, _ = load_mono_32k(Path(cp)); dur = len(x) / SR
        need = set()
        for st in g.start_s:
            need.update(range(int(np.ceil((st - HALF) / HOP)), int(np.floor((st + 5 + HALF) / HOP)) + 1))
        sc = {}
        for kk in sorted(need):
            c = kk * HOP
            if c - HALF < 0 or c + HALF > dur:
                continue
            a0 = int(round((c - HALF) * SR))
            seg = resample_poly(x[a0:a0 + int(2 * HALF * SR)].astype(np.float64), 3, 2).astype(np.float32)
            seg = np.pad(seg, (0, max(0, 144000 - len(seg))))[:144000]
            it.set_tensor(inp, seg[None]); it.invoke()
            o = it.get_tensor(outp)[0]
            sc[kk] = float((1 / (1 + np.exp(-o[keep]))).max())
        for wid, st in zip(g.window_id, g.start_s):
            tt = st + tf
            lo, hi = np.ceil((tt - HALF) / HOP).astype(int), np.floor((tt + HALF) / HOP).astype(int)
            mn = np.zeros(NF, np.float32); me = np.zeros(NF, np.float32)
            for f in range(NF):
                v = [sc[q] for q in range(lo[f], hi[f] + 1) if q in sc]
                if v:
                    mn[f] = min(v); me[f] = sum(v) / len(v)
            ids.append(wid); Pmin.append(mn.astype(np.float16)); Pmean.append(me.astype(np.float16))
        if i % 20 == 0:
            print(f"[{k}/{n}] {i + 1}/{S.cache_path.nunique()} files, {len(ids)} windows, {(time.time() - t0) / 60:.1f} min", flush=True)
    np.savez(out / f"act_shard{k}.tmp.npz", ids=np.array(ids), Pmin=np.stack(Pmin), Pmean=np.stack(Pmean))
    (out / f"act_shard{k}.tmp.npz").rename(dst)
    print(f"[{k}/{n}] DONE {len(ids)} windows", flush=True)


def merge(n, fd, out):
    D = [np.load(out / f"act_shard{k}.npz") for k in range(n)]
    ids = np.concatenate([d["ids"] for d in D]); pos = {w: i for i, w in enumerate(ids)}
    for kind in ["min", "mean"]:
        P = np.concatenate([d["P" + kind] for d in D]); (out / kind).mkdir(exist_ok=True)
        for g in GROUPS:
            w = pd.read_csv(fd / f"ids_{g}.csv").window_id
            miss = [x for x in w if x not in pos]
            if miss:
                raise SystemExit(f"{g}: {len(miss)} windows missing, e.g. {miss[:3]}")
            np.save(out / kind / f"P_{g}.npy", P[[pos[x] for x in w]])
    print(f"merged {len(ids)} windows", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo"); ap.add_argument("model_dir"); ap.add_argument("feat"); ap.add_argument("out")
    ap.add_argument("--shard"); ap.add_argument("--merge", type=int)
    a = ap.parse_args()
    repo = Path(a.repo).resolve(); sys.path.insert(0, str(repo))
    fd, out = Path(a.feat), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.merge:
        merge(a.merge, fd, out)
    else:
        run_shard(a, repo, fd, out)


if __name__ == "__main__":
    main()
