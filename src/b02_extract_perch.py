"""Baselines, step 2: run frozen Perch 2.0 (ONNX) once on every 5 s window.

Input audio is the team's 32 kHz mono 16-bit FLAC; samples are scaled to
[-1, 1) and fed as-is (no gain, no filtering). The last window of each
recording is zero-padded, matching b01_windows.py.

Writes one file per recording, out_dir/<recording_id>.npz, with
  emb    [n_windows, 1536]   float16
  logits [n_windows, 14795]  float16
Recordings already done are skipped, so the run can be stopped and resumed.
--shard i/n processes every n-th recording (to run n processes in parallel).

Usage: python b02_extract_perch.py <windows.csv> <audio_dir> <model.onnx> <out_dir>
           [--threads 8] [--shard 0/1] [--limit N]
"""
import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import soundfile as sf

SR = 32_000
WIN = 5 * SR


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("windows"); ap.add_argument("audio_dir"); ap.add_argument("model"); ap.add_argument("out_dir")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    k, n = map(int, a.shard.split("/"))
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)

    win = pd.read_csv(a.windows)
    counts = win.groupby("recording_id").size()
    recs = sorted(counts.index)[k::n]
    if a.limit:
        recs = recs[:a.limit]

    so = ort.SessionOptions()
    so.intra_op_num_threads = a.threads
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(a.model, so, providers=["CPUExecutionProvider"])
    if k == 0:
        (out / "MODEL_SHA256").write_text(hashlib.sha256(Path(a.model).read_bytes()).hexdigest() + "\n")

    t_start, done_w = time.time(), 0
    for j, rid in enumerate(recs):
        dest = out / f"{rid}.npz"
        if dest.exists():
            continue
        x, sr = sf.read(str(Path(a.audio_dir) / f"{rid}.flac"), dtype="float32", always_2d=False)
        assert sr == SR and x.ndim == 1, (rid, sr, x.shape)
        nw = int(counts[rid])
        buf = np.zeros(nw * WIN, dtype=np.float32)
        m = min(len(x), len(buf)); buf[:m] = x[:m]
        emb = np.empty((nw, 1536), np.float16); lg = np.empty((nw, 14795), np.float16)
        for i in range(nw):
            o = sess.run(["embedding", "label"], {"inputs": buf[i * WIN:(i + 1) * WIN][None]})
            emb[i] = o[0][0]; lg[i] = o[1][0]
        tmp = out / f"{rid}.tmp.npz"
        np.savez(tmp, emb=emb, logits=lg)
        tmp.rename(dest)
        done_w += nw
        if j % 25 == 0 or j == len(recs) - 1:
            el = time.time() - t_start
            print(f"[shard {k}/{n}] {j + 1}/{len(recs)} recordings, {done_w} windows, "
                  f"{1000 * el / max(done_w, 1):.0f} ms/window, {el / 60:.1f} min", flush=True)
    print(f"[shard {k}/{n}] DONE", flush=True)


if __name__ == "__main__":
    main()
