"""Doc 57 amendment 5: Bird MixIT separation, then Perch on every separated source.

Per window of the b41/b46 subset: 5 s at 32 kHz (stored audio, untouched) -> resample to 22.05 kHz -> Bird MixIT
(Denton et al. 2022 public checkpoint, 4 or 8 sources) -> each source resampled back to 32 kHz -> perch_normalize ->
same Perch ONNX -> vocab-mapped logits. Writes <out>/MIX_shard{k}_part{p}.npz with wid and P [n, S, 362] f16.
`test` mode separates one window and prints mixture consistency and timing.

Usage: python b84_mixit.py <repo> <name_map.csv> <model_dir> <num_sources> <out_dir> --shard k/n [--threads 2] [--test]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).parent))
SR, N, PART = 32000, 160000, 300


def main():
    ap = argparse.ArgumentParser()
    for k in ["repo", "name_map", "model_dir", "ns", "out"]:
        ap.add_argument(k)
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    ns = int(a.ns)
    repo = Path(a.repo).resolve(); sys.path.insert(0, str(repo))
    import tensorflow.compat.v1 as tf
    tf.disable_eager_execution()
    tf.config.threading.set_intra_op_parallelism_threads(a.threads); tf.config.threading.set_inter_op_parallelism_threads(1)
    import onnxruntime as ort
    from pam.common import load_config, perch_normalize, load_mono_32k
    import b12_team_baselines as b12
    from b41_split_scores import window_subset
    cfg = load_config(str(repo / "config.yaml"))
    so = ort.SessionOptions(); so.intra_op_num_threads = a.threads; so.inter_op_num_threads = 1
    perch = ort.InferenceSession(str(repo / cfg["paths"]["perch_onnx"]), so, providers=["CPUExecutionProvider"])
    W, _, vocab = b12.load_windows(repo)
    nm = pd.read_csv(a.name_map, dtype={"perch_idx": str})
    pidx = dict(zip(nm["class_key"], nm["perch_idx"].fillna("")))
    groups = [[int(i) for i in pidx.get(k, "").split("|") if i] for k in vocab["species_key"]]
    # separator graph
    md = Path(a.model_dir); ckpt = str(sorted(md.glob("model.ckpt-*.index"))[0])[:-len(".index")]
    g = tf.Graph()
    with g.as_default():
        inp = tf.placeholder(tf.float32, [1, 1, None])
        saver = tf.train.import_meta_graph(str(md / "inference.meta"), input_map={"input_audio/receiver_audio:0": inp})
        outp = g.get_tensor_by_name("denoised_waveforms:0")
    sess = tf.Session(graph=g, config=tf.ConfigProto(intra_op_parallelism_threads=a.threads, inter_op_parallelism_threads=1))
    saver.restore(sess, ckpt)

    def separate(w32):
        w22 = resample_poly(w32, 441, 640).astype(np.float32)
        s22 = sess.run(outp, {inp: w22[None, None]})[0]  # [S, T22]
        s32 = resample_poly(s22, 640, 441, axis=1)[:, :N]
        return np.pad(s32, ((0, 0), (0, N - s32.shape[1]))).astype(np.float32), w22, s22

    def score(X):
        Lg = np.concatenate([perch.run(["label"], {"inputs": X[i:i + 16]})[0] for i in range(0, len(X), 16)])
        P = np.full((len(Lg), len(groups)), np.nan, np.float32)
        for j, gg in enumerate(groups):
            if gg:
                P[:, j] = Lg[:, gg].max(1)
        return P

    S = window_subset(W)
    if a.test:
        r = S.iloc[0]; x, _ = load_mono_32k(Path(r.cache_path))
        w = x[int(round(r.start_s * SR)):int(round(r.start_s * SR)) + N]; w = np.pad(w, (0, N - len(w)))
        t = time.time(); src, w22, s22 = separate(w); t1 = time.time() - t
        t = time.time(); P = score(np.stack([perch_normalize(s) for s in src])); t2 = time.time() - t
        Pm = score(perch_normalize(w)[None])
        print("sources", src.shape, "mixture consistency rel err", float(np.abs(s22.sum(0) - w22).max() / (np.abs(w22).max() + 1e-9)),
              "source rms", np.sqrt((src ** 2).mean(1)).round(5).tolist(), "mix rms", float(np.sqrt((w ** 2).mean())))
        print(f"separate {t1:.2f}s, perch {t2:.2f}s; top clip species logit {np.nanmax(Pm):.2f}, per-source max {np.nanmax(P, 1).round(2).tolist()}")
        print("TEST DONE", flush=True)
        return
    k, n = map(int, a.shard.split("/"))
    S = S[S.cache_path.isin(sorted(S.cache_path.unique())[k::n])]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    done = set()
    for f in out.glob(f"MIX_shard{k}_part*.npz"):
        done.update(np.load(f)["wid"].tolist())
    part = len(list(out.glob(f"MIX_shard{k}_part*.npz")))
    buf_w, buf_p = [], []
    todo = int((~S.window_id.isin(done)).sum()); t0, nw = time.time(), 0
    for cp, gdf in S.groupby("cache_path"):
        gdf = gdf[~gdf.window_id.isin(done)]
        if gdf.empty:
            continue
        x, _ = load_mono_32k(Path(cp))
        for r in gdf.itertuples():
            w = x[int(round(r.start_s * SR)):int(round(r.start_s * SR)) + N]; w = np.pad(w, (0, N - len(w)))
            src, _, _ = separate(w)
            buf_w.append(r.window_id); buf_p.append(score(np.stack([perch_normalize(s) for s in src])))
            nw += 1
            if nw % PART == 0:
                np.savez(out / f"MIX_shard{k}_part{part:04d}.npz", wid=np.array(buf_w), P=np.stack(buf_p).astype(np.float16))
                part += 1; buf_w, buf_p = [], []
                el = time.time() - t0
                print(f"[{k}/{n}] {nw}/{todo} windows, {el / 60:.1f} min, eta {el / nw * (todo - nw) / 60:.0f} min", flush=True)
    if buf_w:
        np.savez(out / f"MIX_shard{k}_part{part:04d}.npz", wid=np.array(buf_w), P=np.stack(buf_p).astype(np.float16))
    print(f"[{k}/{n}] DONE {nw} windows", flush=True)


if __name__ == "__main__":
    main()
