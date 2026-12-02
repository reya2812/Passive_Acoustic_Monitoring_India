"""[b19: copy of b11 mode A that also saves Perch's spatial_embedding [16 time x 4 freq x 1536] in float16,
for pilot 2 (spatial head). Same windows, input normalisation and ONNX file as b11.]

Perch 2.0 features for the team protocol (START_HERE.md): Baseline A and Baseline B.

Uses the team's preprocessing code (preprocessing/pam) so windows, labels, mixing and Perch input
normalisation are exactly theirs:
  * windows  : IENWindows(cfg, split) for train / val / test / test_region (use == True, source ien_a)
  * input    : perch_normalize (remove mean, peak 0.25), applied last, after any mixing
  * model    : models/perch_v2.onnx (the official Kaggle Perch v2 ONNX export; SHA-256 recorded)

mode A : every real window of the four splits. Each recording is read once and cut with cut_window
         (verified byte-identical to IENWindows._load).
mode B : cost option (b) from START_HERE.md: K fixed epochs of the train set with MixConfig(p_mix=0.5),
         seeded by (seed, epoch, index) inside IENWindows. Only mixed items need Perch; unmixed items
         are the real windows already extracted in mode A.

Output: out_dir/<mode>_shard<k>_part<j>.npz with ids, emb [n,1536] f16, logits [n,14795] f16 (mode A)
or emb + per-item metadata (mode B). Finished parts are skipped on restart (resumable).

Usage: python b11_extract_team.py A|B <repo_preprocessing_dir> <out_dir> --shard k/n [--threads 2]
       [--epochs 0,1] [--seed 1404] [--limit N]
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

PART = 500  # items per saved part


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["A"]); ap.add_argument("repo"); ap.add_argument("out_dir")
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--epochs", default="0,1"); ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--p_mix", type=float, default=0.5); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    repo = Path(a.repo).resolve()
    sys.path.insert(0, str(repo))
    from pam.common import load_config, perch_normalize, cut_window
    from pam.augment import IENWindows, MixConfig
    import onnxruntime as ort

    cfg = load_config(str(repo / "config.yaml"))
    k, n = map(int, a.shard.split("/"))
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    onnx = repo / cfg["paths"]["perch_onnx"]
    so = ort.SessionOptions(); so.intra_op_num_threads = a.threads; so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx), so, providers=["CPUExecutionProvider"])
    if k == 0:
        (out / "MODEL_SHA256").write_text(hashlib.sha256(onnx.read_bytes()).hexdigest() + "\n")

    def perch(x):
        e, sp_ = sess.run(["embedding", "spatial_embedding"], {"inputs": perch_normalize(x)[None]})
        return e[0], sp_[0]

    done = set()
    for f in out.glob(f"{a.mode}_shard{k}_part*.npz"):
        done.update(np.load(f, allow_pickle=True)["ids"].tolist())
    part_no = len(list(out.glob(f"{a.mode}_shard{k}_part*.npz")))
    buf = {"ids": [], "emb": [], "logits": [], "meta": []}

    def flush():
        nonlocal part_no
        if not buf["ids"]:
            return
        d = dict(ids=np.array(buf["ids"], dtype=object), emb=np.stack(buf["emb"]).astype(np.float16))
        if buf["logits"]:
            d["spatial"] = np.stack(buf["logits"])
        if buf["meta"]:
            d["meta"] = np.array([json.dumps(m) for m in buf["meta"]], dtype=object)
        tmp = out / f"{a.mode}_shard{k}_part{part_no:04d}.tmp.npz"
        np.savez(tmp, **d)
        tmp.rename(out / f"{a.mode}_shard{k}_part{part_no:04d}.npz")
        part_no += 1
        for v in buf.values():
            v.clear()

    t0, cnt = time.time(), 0

    def progress(total):
        if cnt % 500 == 0:
            el = time.time() - t0
            print(f"[{a.mode} {k}/{n}] {cnt}/{total} new items, {1000 * el / max(cnt, 1):.0f} ms/item, "
                  f"{el / 60:.1f} min", flush=True)

    if a.mode == "A":
        rows = []
        for split in ["train", "val", "test", "test_region"]:
            ds = IENWindows(cfg, split, mix=None)
            rows.append(ds.W[["window_id", "file", "start_s", "cache_path"]].assign(split=split))
        W = pd.concat(rows, ignore_index=True)
        # balance shards by window count: greedy over files, largest first
        sizes = W.groupby("file").size().sort_values(ascending=False)
        load = [0] * n; owner = {}
        for f, s in sizes.items():
            j = int(np.argmin(load)); owner[f] = j; load[j] += s
        W = W[W["file"].map(owner) == k].sort_values(["file", "start_s"])
        W = W[~W["window_id"].isin(done)]
        if a.limit:
            W = W.head(a.limit)
        total = len(W)
        print(f"[A {k}/{n}] {total} windows to do ({len(done)} already done)", flush=True)
        for f, g in W.groupby("file", sort=False):
            x, sr = sf.read(g["cache_path"].iloc[0], dtype="float32", always_2d=False)
            assert sr == 32000 and x.ndim == 1, (f, sr, x.shape)
            for r in g.itertuples():
                e, l = perch(cut_window(x, sr, r.start_s, 5.0))
                buf["ids"].append(r.window_id); buf["emb"].append(e); buf["logits"].append(l.astype(np.float16))
                cnt += 1; progress(total)
                if len(buf["ids"]) >= PART:
                    flush()
        flush()
    else:
        ds = IENWindows(cfg, "train", mix=MixConfig(p_mix=a.p_mix), seed=a.seed)
        items = [(int(e), i) for e in a.epochs.split(",") for i in range(len(ds))
                 if (int(e) * len(ds) + i) % n == k]
        items = [(e, i) for e, i in items if f"{e}:{i}" not in done]
        if a.limit:
            items = items[:a.limit]
        total = len(items)
        print(f"[B {k}/{n}] {total} items to do ({len(done)} already done), seed {ds.seed}", flush=True)
        cur_epoch = None
        for e, i in items:
            if e != cur_epoch:
                ds.set_epoch(e); cur_epoch = e
            it = ds[i]
            meta = {"epoch": e, "idx": i, "window_id": it["window_id"], "mixed": bool(it["mixed"]),
                    "target": np.flatnonzero(it["target"]).tolist()}
            if it["mixed"]:
                meta.update({kk: it[kk] for kk in ("partner", "seg_len_s", "seg_start_b", "paste_at_a",
                                                   "rel_db", "n_partner_calls_kept")})
                emb, _ = perch(it["audio"])
            else:
                emb = np.zeros(1536, np.float32)  # unmixed: use the mode-A embedding of the real window
            buf["ids"].append(f"{e}:{i}"); buf["emb"].append(emb); buf["meta"].append(meta)
            cnt += 1; progress(total)
            if len(buf["ids"]) >= PART:
                flush()
        flush()
    print(f"[{a.mode} {k}/{n}] DONE", flush=True)


if __name__ == "__main__":
    main()
