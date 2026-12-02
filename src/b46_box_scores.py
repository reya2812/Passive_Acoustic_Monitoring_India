"""Doc 31 (step 1, oracle boxes): Perch scores on each human call box, aggregated per 5 s grid window.

SIL: the grid window itself; audio outside [t0-0.25, t1+0.25] (window-relative) set to zero; band-passed to
     [f_low-200, f_high+200] Hz when the box has annotated frequency bounds.
V5:  5 s centred on the box (inside the recording); outside the box +-0.25 s turned down 20 dB; same band-pass.
Boxes = window_boxes.csv rows whose box_id is in the call-level set (outer bouts removed).
Saves per window with >= 1 box: Pmax / Pmean over boxes of the vocab-mapped Perch logits (b41 format,
so b42.load_kind reads it). Windows: val / test / test_region + 50% of train recordings (b41.window_subset).

Usage: python b46_box_scores.py <repo> <name_map.csv> <call_level.csv> <out_dir> SIL|V5 --shard k/n [--threads 2] [--gpu]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, str(Path(__file__).parent))
SR, N, MARGIN, ATT, PART, SEED = 32000, 160000, 0.25, 0.1, 300, 1404


def bandpass(w, lo, hi, annotated):
    if not annotated:
        return w
    lo, hi = max(lo - 200.0, 20.0), min(hi + 200.0, SR / 2 - 100)
    if hi - lo <= 100 or (lo <= 20.0 and hi >= SR / 2 - 100):
        return w
    sos = butter(4, [lo, hi], btype="band", fs=SR, output="sos") if lo > 20.0 else \
        butter(4, hi, btype="low", fs=SR, output="sos")
    return sosfiltfilt(sos, w).astype(np.float32)


def view_sil(win, t0, t1, flo, fhi, ann):
    tt = np.arange(N) / SR
    keep = (tt >= t0 - MARGIN) & (tt <= t1 + MARGIN)
    return bandpass(np.where(keep, win, 0.0).astype(np.float32), flo, fhi, ann)


def view_v5(x, dur, t0, t1, flo, fhi, ann):
    c = 0.5 * (t0 + t1)
    a0, a1 = max(t0 - MARGIN, 0.0), min(t1 + MARGIN, dur)
    if a1 - a0 > 5.0:
        a0, a1 = c - 2.5, c + 2.5
    s = min(max(c - 2.5, 0.0), max(dur - 5.0, 0.0))
    w = x[int(round(s * SR)):int(round(s * SR)) + N]
    w = np.pad(w, (0, N - len(w)))
    tt = s + np.arange(N) / SR
    v = np.where((tt >= a0) & (tt <= a1), w, w * ATT).astype(np.float32)
    return bandpass(v, flo, fhi, ann)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo"); ap.add_argument("name_map"); ap.add_argument("calls"); ap.add_argument("out")
    ap.add_argument("kind", choices=["SIL", "V5"])
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--save_boxes", action="store_true", help="doc 48: also save every box's own logits (BOX_*.npz)")
    ap.add_argument("--boxes_csv", default=None, help="detector boxes (window_id, box_id, t0, t1, f_low, f_high; window-relative s / Hz)")
    a = ap.parse_args()
    repo = Path(a.repo).resolve(); sys.path.insert(0, str(repo))
    from pam.common import load_config, perch_normalize, load_mono_32k, cut_window
    import onnxruntime as ort
    import b12_team_baselines as b12
    from b41_split_scores import window_subset
    cfg = load_config(str(repo / "config.yaml"))
    so = ort.SessionOptions(); so.intra_op_num_threads = a.threads; so.inter_op_num_threads = 1
    if a.gpu:
        ort.preload_dlls()
    prov = ["CUDAExecutionProvider", "CPUExecutionProvider"] if a.gpu else ["CPUExecutionProvider"]
    sess = ort.InferenceSession(str(repo / cfg["paths"]["perch_onnx"]), so, providers=prov)
    print("providers:", sess.get_providers(), flush=True)
    W, _, vocab = b12.load_windows(repo)
    nm = pd.read_csv(a.name_map, dtype={"perch_idx": str})
    pidx = dict(zip(nm["class_key"], nm["perch_idx"].fillna("")))
    groups = [[int(i) for i in pidx.get(k, "").split("|") if i] for k in vocab["species_key"]]

    S = window_subset(W)
    if a.boxes_csv:                                                   # doc 36: automatic detector boxes
        B = pd.read_csv(a.boxes_csv)
        B = B[B.window_id.isin(S.window_id)].merge(S[["window_id", "start_s"]], on="window_id")
        B = B.assign(t0_abs=B.start_s + B.t0, t1_abs=B.start_s + B.t1, freq_annotated=True).drop(columns="start_s")
    else:
        B = pd.read_csv(repo / "data/processed/window_boxes.csv", usecols=["window_id", "box_id", "t0", "t1"])
        C = pd.read_csv(a.calls, usecols=["box_id", "t0", "t1", "f_low", "f_high", "freq_annotated"])
        B = B[B.window_id.isin(S.window_id)].merge(C, on="box_id", suffixes=("", "_abs"))   # inner: call-level only
    S = S[S.window_id.isin(B.window_id)]
    k, n = map(int, a.shard.split("/"))
    files = sorted(S.cache_path.unique())[k::n]
    S = S[S.cache_path.isin(files)]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    done = set()
    for f in out.glob(f"{a.kind}_shard*_part*.npz"):          # resume across any earlier sharding
        done.update(np.load(f)["ids"].tolist())
    part = len(list(out.glob(f"{a.kind}_shard{k}_part*.npz")))
    bx = {w: g for w, g in B.groupby("window_id")}

    def mapped(L):
        P = np.full((L.shape[0], len(groups)), np.nan, np.float32)
        for j, g in enumerate(groups):
            if g:
                P[:, j] = L[:, g].max(1)
        return P

    cpu = {}

    def run1(x):                                   # GPU out-of-memory -> smaller batches, then a CPU session
        try:
            return sess.run(["label"], {"inputs": x})[0]
        except Exception:
            try:
                return np.concatenate([sess.run(["label"], {"inputs": x[i:i + 2]})[0] for i in range(0, len(x), 2)])
            except Exception:
                if "s" not in cpu:
                    print("GPU failed twice; falling back to CPU", flush=True)
                    cpu["s"] = ort.InferenceSession(str(repo / cfg["paths"]["perch_onnx"]), so,
                                                    providers=["CPUExecutionProvider"])
                return cpu["s"].run(["label"], {"inputs": x})[0]

    def perch(X):
        Ls = [run1(X[i:i + 16]) for i in range(0, len(X), 16)]
        return mapped(np.concatenate(Ls))

    if k == 0:   # sanity: unmodified grid windows reproduce the cached Perch logits
        zt = np.load(Path(__file__).parents[1] / "results/team_baselines/scores.npz")
        pos = {w: i for i, w in enumerate(zt["window_id"])}
        for _, r in S.head(2).iterrows():
            x, _ = load_mono_32k(Path(r.cache_path))
            P = perch(perch_normalize(cut_window(x, SR, r.start_s, 5.0))[None])[0]
            ref = zt["Perch_logits"][pos[r.window_id]]; m = ~np.isnan(P)
            assert np.allclose(P[m], ref[m], atol=0.05, rtol=0.02), "pipeline does not reproduce cached logits"
        print("sanity: cached Perch logits reproduced", flush=True)

    buf = {"ids": [], "Pmax": [], "Pmean": [], "nbox": []}
    bbuf = {"wid": [], "box": [], "t0": [], "t1": [], "P": []}

    def flush():
        nonlocal part
        if buf["ids"]:
            np.savez(out / f"{a.kind}_shard{k}_part{part:04d}.npz", ids=np.array(buf["ids"]),
                     Pmax=np.stack(buf["Pmax"]).astype(np.float16), Pmean=np.stack(buf["Pmean"]).astype(np.float16),
                     nbox=np.array(buf["nbox"]))
            if a.save_boxes and bbuf["box"]:
                np.savez(out / f"BOX_shard{k}_part{part:04d}.npz", wid=np.array(bbuf["wid"]), box=np.array(bbuf["box"]),
                         t0=np.array(bbuf["t0"]), t1=np.array(bbuf["t1"]), P=np.stack(bbuf["P"]).astype(np.float16))
            part += 1
            for v in list(buf.values()) + list(bbuf.values()):
                v.clear()

    t_start, cnt = time.time(), 0
    todo = int((~S.window_id.isin(done)).sum())
    for cp, g in S.groupby("cache_path"):
        g = g[~g.window_id.isin(done)]
        if g.empty:
            continue
        x, _ = load_mono_32k(Path(cp)); dur = len(x) / SR
        v5cache = {}
        for wid, st in zip(g.window_id, g.start_s):
            bb = bx[wid]
            if a.kind == "SIL":
                win = cut_window(x, SR, st, 5.0).astype(np.float32)
                X = np.stack([perch_normalize(view_sil(win, b.t0, b.t1, b.f_low, b.f_high, bool(b.freq_annotated)))
                              for b in bb.itertuples()])
                P = perch(X)
            else:
                need = [b for b in bb.itertuples() if b.box_id not in v5cache]
                if need:
                    X = np.stack([perch_normalize(view_v5(x, dur, b.t0_abs, b.t1_abs, b.f_low, b.f_high,
                                                          bool(b.freq_annotated))) for b in need])
                    for b, p in zip(need, perch(X)):
                        v5cache[b.box_id] = p
                P = np.stack([v5cache[b] for b in bb.box_id])
            buf["ids"].append(wid); buf["Pmax"].append(np.max(P, 0)); buf["Pmean"].append(np.mean(P, 0))
            if a.save_boxes:
                bbuf["wid"] += [wid] * len(bb); bbuf["box"] += bb.box_id.tolist()
                bbuf["t0"] += bb.t0.tolist(); bbuf["t1"] += bb.t1.tolist(); bbuf["P"] += list(P)
            buf["nbox"].append(len(bb))
            cnt += 1
            if len(buf["ids"]) >= PART:
                flush()
                el = time.time() - t_start
                print(f"[{a.kind} {k}/{n}] {cnt}/{todo} windows, {el / 60:.1f} min, "
                      f"eta {el / cnt * (todo - cnt) / 60:.0f} min", flush=True)
    flush()
    print(f"[{a.kind} {k}/{n}] DONE {cnt} windows", flush=True)


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    main()
