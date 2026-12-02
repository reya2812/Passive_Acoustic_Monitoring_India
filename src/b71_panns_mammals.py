"""Doc 48 WP6: PANNs (AudioSet) as a mammal specialist for the 3 test mammals AudioSet names.

Canis lupus <- max(Dog, Bark, Yip, Howl, Bow-wow, Growling, Whimper (dog)); Felis catus <- max(Cat, Purr, Meow, Hiss,
Caterwaul); Homo sapiens <- max(Speech, Male speech, Female speech, Child speech, Conversation, Laughter, Shout).
Clip score = max over the 501 SED frames, as a logit. Saved as kind "PN" (b41 format; other species NaN).
eval: NONE vs NONE+PN and (NONE+BN) vs (NONE+BN+PN), fixed b47 fit (lam on val), mapped-only (others 0).
Rule (doc 48 WP6): KEEP if mammal test cmAP diff >= +0.01 with CI lo > 0 (Jharkhand has no mammals).

Usage: python b71_panns_mammals.py <repo> <out_dir> score --shard k/n
       python b71_panns_mammals.py <repo> <out_dir> eval <team_baselines_dir> <learned_fusion_dir> <bn_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
SR = 32000
MAP = {"Canis lupus": ["Dog", "Bark", "Yip", "Howl", "Bow-wow", "Growling", "Whimper (dog)"],
       "Felis catus": ["Cat", "Purr", "Meow", "Hiss", "Caterwaul"],
       "Homo sapiens": ["Speech", "Male speech, man speaking", "Female speech, woman speaking",
                        "Child speech, kid speaking", "Conversation", "Laughter", "Shout"]}


def main():
    repo, out, cmd = Path(sys.argv[1]).resolve(), Path(sys.argv[2]), sys.argv[3]
    out.mkdir(parents=True, exist_ok=True); sys.path.insert(0, str(repo))
    import b12_team_baselines as b12
    W, Y, vocab = b12.load_windows(repo)
    sci = vocab.species_name.str.split().str[:2].str.join(" ").to_numpy()
    cols = {s: int(np.flatnonzero(sci == s)[0]) for s in MAP}
    if cmd == "score":
        import torch
        torch.set_num_threads(2)
        from panns_inference import SoundEventDetection
        from panns_inference.config import labels
        idx = {s: [labels.index(c) for c in cl] for s, cl in MAP.items()}
        from pam.common import load_mono_32k, cut_window
        from b41_split_scores import window_subset
        S = window_subset(W)
        k, n = map(int, sys.argv[5].split("/"))
        files = sorted(S.cache_path.unique())[k::n]; S = S[S.cache_path.isin(files)]
        sed = SoundEventDetection(checkpoint_path=None, device="cpu")
        ids, rows = [], []
        for cp, g in S.groupby("cache_path"):
            x, _ = load_mono_32k(Path(cp))
            X = np.stack([cut_window(x, SR, st, 5.0).astype(np.float32) for st in g.start_s])
            for j in range(0, len(X), 16):
                fw = sed.inference(X[j:j + 16]).max(1)          # [b, 527] clip = max over frames
                for r in fw:
                    v = np.full(len(vocab), np.nan, np.float32)
                    for s, ii in idx.items():
                        p = float(np.clip(r[ii].max(), 1e-6, 1 - 1e-6)); v[cols[s]] = np.log(p / (1 - p))
                    rows.append(v)
            ids += g.window_id.tolist()
        P = np.stack(rows).astype(np.float16)
        np.savez(out / f"PN_shard{k}_part0000.npz", ids=np.array(ids), Pmax=P, Pmean=P)
        print("DONE", len(ids), flush=True)
        return
    import b64_fitlib as L
    tdir, lfdir, bdir = (Path(x) for x in sys.argv[4:7])
    B = L.Base(repo, tdir, lfdir); rng = np.random.default_rng(L.SEED)
    pn = tuple(np.nan_to_num(a, nan=0.0) for a in B.kind(out, "PN", fill=None))
    bn = B.kind(bdir, "BN", fill="P")
    mam = np.flatnonzero(B.taxon == "Mammalia")
    res = {}
    for nm, base_ex in [("refit", []), ("refit+BirdNET", list(bn))]:
        a = L.best(L.fit(B, base_ex)); b = L.best(L.fit(B, base_ex + list(pn)))
        Sa, Sb = a[1][1], b[1][1]
        d = L.diff(B, Sa, Sb, "test", rng, mam)
        res[nm] = {"mammals_test": {"without": L.cm(B, Sa, "test", mam), "with": L.cm(B, Sb, "test", mam), **d},
                   "all_test": L.diff(B, Sa, Sb, "test", rng), "region": L.diff(B, Sa, Sb, "test_region", rng),
                   "per_species_test_AP": {s: [b12._ap(B.Y[B.sp["test"]][:, c], Sa[B.sp["test"]][:, c]),
                                               b12._ap(B.Y[B.sp["test"]][:, c], Sb[B.sp["test"]][:, c])]
                                           for s, c in cols.items() if B.Y[B.sp["test"]][:, c].sum() > 0},
                   "decision": "KEEP" if d["diff"] >= 0.01 and d["ci95"][0] > 0 else "NOT KEPT"}
        print(nm, json.dumps(res[nm], default=float), flush=True)
    (out / "metrics.json").write_text(json.dumps(res, indent=2, default=float))


if __name__ == "__main__":
    main()
