"""Doc 44 test 1: does a second singing species push down Perch's score for the first (softmax penalty)?

make:    pick 1,500 (A, B, E) train triplets (seed 1404) -> triplets.csv
score:   score A's species on A, A+B, A+E with perch (env) or birdnet (envbn) -> scores_<model>.npz (shardable)
analyze: standardised penalty = (s(A+B)-s(A)) - (s(A+E)-s(A)), / SD of s(A); bootstrap over A recordings

Usage: python b62_overlap_penalty.py <repo> <out_dir> make
       python b62_overlap_penalty.py <repo> <out_dir> score perch|birdnet [--shard k/n] [--name_map CSV] [--bn_dir DIR]
       python b62_overlap_penalty.py <repo> <out_dir> analyze
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
SR, SEED, NT = 32000, 1404, 1500


def bn_cols(vocab, labels_file):
    labels = [l.strip().split("_")[0] for l in open(labels_file)]
    li = {n: i for i, n in enumerate(labels)}
    sci = vocab["species_name"].str.split().str[:2].str.join(" ")
    return np.array([li.get(n, -1) if t == "Aves" else -1 for n, t in zip(sci, vocab["taxon_class"])])


def make(repo, out, bn_dir):
    import b12_team_baselines as b12
    W, Y, vocab = b12.load_windows(repo)
    col = bn_cols(vocab, bn_dir / "BirdNET_GLOBAL_6K_V2.4_Labels.txt")
    has_p = ~np.isnan(np.load(Path(__file__).parents[1] / "results/team_baselines/scores.npz")["Perch_logits"]).all(0)
    tr = (W.split == "train").to_numpy(); n = Y.sum(1)
    one = tr & (n == 1)
    sp = np.where(one, Y.argmax(1), -1)
    birds = (vocab.taxon_class == "Aves").to_numpy()
    okA = one & (W.n_boxes > 0).to_numpy() & np.isin(sp, np.flatnonzero(birds & has_p & (col >= 0)))
    okB = one & (W.n_boxes > 0).to_numpy() & np.isin(sp, np.flatnonzero(birds))
    okE = tr & (n == 0) & (W.n_boxes == 0).to_numpy()
    rng = np.random.default_rng(SEED)
    A = rng.choice(np.flatnonzero(okA), NT, replace=False)
    Bi, Ei, files = np.flatnonzero(okB), np.flatnonzero(okE), W.file.to_numpy()
    rows = []
    for a in A:
        while True:
            b = rng.choice(Bi)
            if sp[b] != sp[a] and files[b] != files[a]:
                break
        while True:
            e = rng.choice(Ei)
            if files[e] != files[a]:
                break
        rows.append((W.window_id.iloc[a], W.window_id.iloc[b], W.window_id.iloc[e], int(sp[a]), files[a]))
    T = pd.DataFrame(rows, columns=["A", "B", "E", "species_idx", "A_file"])
    T.to_csv(out / "triplets.csv", index=False)
    print(f"{len(T)} triplets; {T.species_idx.nunique()} A species; {T.A_file.nunique()} A recordings")


def audio(repo, W, wid, cache):
    from pam.common import load_mono_32k, cut_window
    r = W.loc[wid]
    if r.cache_path not in cache:
        cache.clear(); cache[r.cache_path] = load_mono_32k(Path(r.cache_path))[0]
    return cut_window(cache[r.cache_path], SR, r.start_s, 5.0).astype(np.float32)


def score(repo, out, model, shard, name_map, bn_dir):
    import b12_team_baselines as b12
    W, _, vocab = b12.load_windows(repo); W = W.set_index("window_id")
    T = pd.read_csv(out / "triplets.csv")
    k, n = map(int, shard.split("/")); T = T.iloc[k::n]
    if model == "perch":
        from pam.common import load_config, perch_normalize
        import onnxruntime as ort
        cfg = load_config(str(repo / "config.yaml"))
        so = ort.SessionOptions(); so.intra_op_num_threads = 2; so.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(repo / cfg["paths"]["perch_onnx"]), so, providers=["CPUExecutionProvider"])
        nm = pd.read_csv(name_map, dtype={"perch_idx": str}); pidx = dict(zip(nm["class_key"], nm["perch_idx"].fillna("")))
        groups = [[int(i) for i in pidx.get(kk, "").split("|") if i] for kk in vocab["species_key"]]

        def f(ws, j):
            L = sess.run(["label"], {"inputs": np.stack([perch_normalize(w) for w in ws])})[0]
            return L[:, groups[j]].max(1)
    else:
        from scipy.signal import resample_poly
        from ai_edge_litert.interpreter import Interpreter
        it = Interpreter(model_path=str(bn_dir / "BirdNET_GLOBAL_6K_V2.4_Model_FP32.tflite"), num_threads=2)
        it.allocate_tensors(); inp, outp = it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]
        col = bn_cols(vocab, bn_dir / "BirdNET_GLOBAL_6K_V2.4_Labels.txt")

        def f(ws, j):
            res = []
            for w in ws:
                w = resample_poly(w.astype(np.float64), 3, 2).astype(np.float32); w = np.pad(w, (0, max(0, 240000 - len(w))))
                L = None
                for s0 in (0, 48000, 96000):
                    it.set_tensor(inp, w[s0:s0 + 144000][None]); it.invoke(); o = it.get_tensor(outp)[0]
                    L = o if L is None else np.maximum(L, o)
                res.append(L[col[j]])
            return np.array(res)
    cache, S = {}, []
    for i, r in enumerate(T.itertuples()):
        a, b, e = (audio(repo, W, w, cache) for w in (r.A, r.B, r.E))
        S.append(f([a, a + b, a + e], r.species_idx))
        if i % 100 == 0:
            print(f"[{model} {k}/{n}] {i}/{len(T)}", flush=True)
    np.savez(out / f"scores_{model}_shard{k}.npz", idx=T.index.to_numpy(), S=np.array(S))
    print("DONE", flush=True)


def analyze(out):
    T = pd.read_csv(out / "triplets.csv")
    rng = np.random.default_rng(SEED); res = {}
    D = {}
    for m in ["perch", "birdnet"]:
        parts = [np.load(f) for f in sorted(out.glob(f"scores_{m}_shard*.npz"))]
        idx = np.concatenate([p["idx"] for p in parts]); S = np.concatenate([p["S"] for p in parts])
        S = S[np.argsort(idx)]; assert len(S) == len(T), f"{m}: {len(S)} of {len(T)} triplets scored"
        sd = S[:, 0].std()
        dB, dE = (S[:, 1] - S[:, 0]) / sd, (S[:, 2] - S[:, 0]) / sd
        D[m] = dB - dE
        res[m] = {"sd_A": float(sd), "mean_dB": float(dB.mean()), "mean_dE": float(dE.mean())}
    files = T.A_file.to_numpy(); uf = np.unique(files); pos = {f: np.flatnonzero(files == f) for f in uf}
    boots = {m: [] for m in ["perch", "birdnet", "diff"]}
    for _ in range(500):
        ii = np.concatenate([pos[f] for f in rng.choice(uf, len(uf))])
        p, b = D["perch"][ii].mean(), D["birdnet"][ii].mean()
        boots["perch"].append(p); boots["birdnet"].append(b); boots["diff"].append(p - b)
    for m in ["perch", "birdnet"]:
        res[m]["penalty"] = float(D[m].mean()); res[m]["ci95"] = np.percentile(boots[m], [2.5, 97.5]).tolist()
    res["perch_minus_birdnet"] = {"diff": float(D["perch"].mean() - D["birdnet"].mean()),
                                  "ci95": np.percentile(boots["diff"], [2.5, 97.5]).tolist()}
    p_ok = res["perch"]["ci95"][1] < 0
    d_ok = res["perch_minus_birdnet"]["ci95"][1] < 0
    b_neg = res["birdnet"]["ci95"][1] < 0
    res["decision"] = ("PENALTY SUPPORTED" if p_ok and d_ok else
                       "PERCH PENALISED, NOT SPECIFIC" if p_ok and b_neg else
                       "PENALTY SUPPORTED (Perch only, difference unclear)" if p_ok else "NOT SUPPORTED")
    res["n_triplets"] = len(T); res["n_A_recordings"] = int(len(uf))
    print(json.dumps(res, indent=2)); (out / "metrics.json").write_text(json.dumps(res, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo"); ap.add_argument("out"); ap.add_argument("cmd"); ap.add_argument("model", nargs="?")
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--name_map", default="data/baselines/name_map/name_map.csv")
    ap.add_argument("--bn_dir", default="envbn/lib/python3.12/site-packages/birdnetlib/models/analyzer")
    a = ap.parse_args()
    repo = Path(a.repo).resolve(); sys.path.insert(0, str(repo))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "make":
        make(repo, out, Path(a.bn_dir))
    elif a.cmd == "score":
        score(repo, out, a.model, a.shard, a.name_map, Path(a.bn_dir))
    else:
        analyze(out)


if __name__ == "__main__":
    main()
