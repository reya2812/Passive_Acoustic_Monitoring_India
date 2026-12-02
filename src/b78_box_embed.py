"""Doc 57 test 3 (inputs): Perch 2.0 embedding (1536-d) AND vocab-mapped logits of the V5 view of every call box,
same view code and window subset as b46 (train_fit + val + test + test_region). CPU only.

Human boxes: data/processed/window_boxes.csv x <calls_csv> (call-level, timing only when the csv has no freq).
Detector boxes: --boxes_csv (window_id, box_id, t0, t1 window-relative).
Writes <out>/BOX_shard{k}_part{p}.npz with wid, box, t0, t1 (window-relative), P [n, 362] f16, E [n, 1536] f16
(the P part is identical in format to b46 --save_boxes, so b70 / b77 read these files too).

Usage: python b78_box_embed.py <repo> <name_map.csv> <calls_csv> <out_dir> --shard k/n [--boxes_csv CSV] [--threads 2]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from b46_box_scores import view_v5, SR  # noqa: E402

PART = 300


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo"); ap.add_argument("name_map"); ap.add_argument("calls"); ap.add_argument("out")
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--boxes_csv", default=None)
    a = ap.parse_args()
    repo = Path(a.repo).resolve(); sys.path.insert(0, str(repo))
    from pam.common import load_config, perch_normalize, load_mono_32k
    import onnxruntime as ort
    import b12_team_baselines as b12
    from b41_split_scores import window_subset
    cfg = load_config(str(repo / "config.yaml"))
    so = ort.SessionOptions(); so.intra_op_num_threads = a.threads; so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(repo / cfg["paths"]["perch_onnx"]), so, providers=["CPUExecutionProvider"])
    W, _, vocab = b12.load_windows(repo)
    nm = pd.read_csv(a.name_map, dtype={"perch_idx": str})
    pidx = dict(zip(nm["class_key"], nm["perch_idx"].fillna("")))
    groups = [[int(i) for i in pidx.get(k, "").split("|") if i] for k in vocab["species_key"]]
    S = window_subset(W)
    if a.boxes_csv:
        B = pd.read_csv(a.boxes_csv)
        B = B[B.window_id.isin(S.window_id)].merge(S[["window_id", "start_s"]], on="window_id")
        B = B.assign(t0_abs=B.start_s + B.t0, t1_abs=B.start_s + B.t1, freq_annotated=True).drop(columns="start_s")
    else:
        B = pd.read_csv(repo / "data/processed/window_boxes.csv", usecols=["window_id", "box_id", "t0", "t1"])
        C = pd.read_csv(a.calls, usecols=["box_id", "t0", "t1", "f_low", "f_high", "freq_annotated"])
        B = B[B.window_id.isin(S.window_id)].merge(C, on="box_id", suffixes=("", "_abs"))
    S = S[S.window_id.isin(B.window_id)]
    k, n = map(int, a.shard.split("/"))
    S = S[S.cache_path.isin(sorted(S.cache_path.unique())[k::n])]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    done = set()
    for f in out.glob("BOX_shard*_part*.npz"):
        done.update(np.load(f)["wid"].tolist())
    part = len(list(out.glob(f"BOX_shard{k}_part*.npz")))
    bx = {w: g for w, g in B.groupby("window_id")}

    def perch(X):
        Ls, Es = [], []
        for i in range(0, len(X), 16):
            e, l = sess.run(["embedding", "label"], {"inputs": X[i:i + 16]})
            Es.append(e); Ls.append(l)
        Lg = np.concatenate(Ls); P = np.full((len(Lg), len(groups)), np.nan, np.float32)
        for j, g in enumerate(groups):
            if g:
                P[:, j] = Lg[:, g].max(1)
        return P, np.concatenate(Es)

    buf = {"wid": [], "box": [], "t0": [], "t1": [], "P": [], "E": []}

    def flush():
        nonlocal part
        if buf["box"]:
            np.savez(out / f"BOX_shard{k}_part{part:04d}.npz", wid=np.array(buf["wid"]), box=np.array(buf["box"]),
                     t0=np.array(buf["t0"]), t1=np.array(buf["t1"]), P=np.stack(buf["P"]).astype(np.float16),
                     E=np.stack(buf["E"]).astype(np.float16))
            part += 1
            for v in buf.values():
                v.clear()

    t_start, cnt, nw = time.time(), 0, 0
    todo = int((~S.window_id.isin(done)).sum())
    for cp, g in S.groupby("cache_path"):
        g = g[~g.window_id.isin(done)]
        if g.empty:
            continue
        x, _ = load_mono_32k(Path(cp)); dur = len(x) / SR
        cache = {}
        for wid in g.window_id:
            bb = bx[wid]
            need = [b for b in bb.itertuples() if b.box_id not in cache]
            if need:
                X = np.stack([perch_normalize(view_v5(x, dur, b.t0_abs, b.t1_abs, b.f_low, b.f_high, bool(b.freq_annotated)))
                              for b in need])
                P, E = perch(X)
                for b, p, e in zip(need, P, E):
                    cache[b.box_id] = (p, e)
            for b in bb.itertuples():
                p, e = cache[b.box_id]
                buf["wid"].append(wid); buf["box"].append(b.box_id); buf["t0"].append(b.t0); buf["t1"].append(b.t1)
                buf["P"].append(p); buf["E"].append(e)
            nw += 1
            if nw % PART == 0:
                flush()
                el = time.time() - t_start
                print(f"[{k}/{n}] {nw}/{todo} windows, {el / 60:.1f} min, eta {el / nw * (todo - nw) / 60:.0f} min", flush=True)
    flush()
    print(f"[{k}/{n}] DONE {nw} windows", flush=True)


if __name__ == "__main__":
    main()
