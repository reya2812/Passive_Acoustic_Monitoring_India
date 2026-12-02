"""Doc 48 WP5: zero-shot call-timing detector from PANNs CNN14 sound-event detection (AudioSet, not trained on our data).

Frame score (10 ms, 501 frames per 5 s window) = max over the AudioSet "Animal" subtree (class indices 72-136).
Writes P_{group}.npy aligned with data/sed_feats/ids_{group}.csv for groups fit / val / test / test_region, so
b60_sed_intervals.py turns them into intervals exactly as for the CRNN (theta picked on val).

Usage: python b69_panns_sed.py <repo> <sed_feats_dir> <out_dir> score --shard k/n
       python b69_panns_sed.py <repo> <sed_feats_dir> <out_dir> merge
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
SR, NF, GROUPS = 32000, 501, ["fit", "val", "test", "test_region"]
ANIMAL = list(range(72, 137))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo"); ap.add_argument("feat"); ap.add_argument("out"); ap.add_argument("cmd")
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    repo, fd, out = Path(a.repo).resolve(), Path(a.feat), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(repo))
    ids = pd.concat([pd.read_csv(fd / f"ids_{g}.csv").assign(group=g) for g in GROUPS], ignore_index=True)
    if a.cmd == "merge":
        D = {}
        for f in sorted(out.glob("panns_shard*.npz")):
            z = np.load(f); D.update(zip(z["ids"].tolist(), z["P"]))
        for g in GROUPS:
            w = pd.read_csv(fd / f"ids_{g}.csv").window_id
            miss = [x for x in w if x not in D]
            assert not miss, f"{g}: {len(miss)} windows missing"
            np.save(out / f"P_{g}.npy", np.stack([D[x] for x in w]).astype(np.float16))
            print(g, len(w), "windows merged", flush=True)
        return
    import torch
    torch.set_num_threads(2)
    from panns_inference import SoundEventDetection
    from panns_inference.config import labels
    assert labels[72] == "Animal" and labels[136] == "Whale vocalization"
    from pam.common import load_mono_32k, cut_window
    import b12_team_baselines as b12
    W, _, _ = b12.load_windows(repo)
    W = W[W.window_id.isin(ids.window_id)]
    k, n = map(int, a.shard.split("/"))
    files = sorted(W.cache_path.unique())[k::n]; W = W[W.cache_path.isin(files)]
    sed = SoundEventDetection(checkpoint_path=None, device="cpu")
    res_ids, res_P = [], []
    for i, (cp, g) in enumerate(W.groupby("cache_path")):
        x, _ = load_mono_32k(Path(cp))
        X = np.stack([cut_window(x, SR, st, 5.0).astype(np.float32) for st in g.start_s])
        for j in range(0, len(X), 16):
            fw = sed.inference(X[j:j + 16])                    # [b, frames, 527]
            p = fw[:, :, ANIMAL].max(-1)
            p = np.pad(p, ((0, 0), (0, max(0, NF - p.shape[1]))), mode="edge")[:, :NF]
            res_P.append(p)
        res_ids += g.window_id.tolist()
        if i % 50 == 0:
            print(f"[panns {k}/{n}] {i}/{len(files)} recordings", flush=True)
    np.savez(out / f"panns_shard{k}.npz", ids=np.array(res_ids), P=np.concatenate(res_P).astype(np.float16))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
