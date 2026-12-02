"""Doc 25: does adding FFT summary features to head A help? Heads A (cached, L2 0.1), A+F and F (L2 on val).

Usage: python b40_fft_head.py <repo> <features_dir> <team_baselines_dir> <fft_npz> <out_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import b12_team_baselines as b12  # noqa: E402
from b16_fusion import TAXA4  # noqa: E402

SEED = 1404


def main(repo, feat, tdir, fft, out):
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "run.log", "a")
    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()
    W, Y, vocab = b12.load_windows(repo)
    z = np.load(fft); assert (z["window_id"] == W["window_id"].to_numpy().astype(str)).all()
    F = z["F"]
    sp = {s: (W["split"] == s).to_numpy() for s in b12.SPLITS}
    tr, va = sp["train"], sp["val"]
    hp = np.load(tdir / "heads.npz")
    emb, _, _ = b12.load_A(feat, W, [0])
    X = ((emb - hp["mu"]) / hp["sd"]).astype(np.float32); del emb
    Fs = ((F - F[tr].mean(0)) / (F[tr].std(0) + 1e-6)).astype(np.float32)
    S = {"A": X @ hp["WA"] + hp["bA"]}
    res = {"A_l2": float(hp["l2A"])}
    for name, M in [("F", Fs), ("A+F", np.concatenate([X, Fs], 1))]:
        (Wt, b), l2, tune = b12.tune_and_fit(name, M[tr], Y[tr], M[va], Y[va], log)
        S[name] = M @ Wt + b; res[f"{name}_l2"] = l2; res[f"{name}_tune"] = tune
    taxon = vocab["taxon_class"].to_numpy(); tax4 = np.where(np.isin(taxon, TAXA4[:3]), taxon, "other")
    rng = np.random.default_rng(SEED)
    files = W["file"].to_numpy()
    for s in ["val", "test", "test_region"]:
        m = sp[s]; r = {}
        for k in ["A", "A+F", "F"]:
            r[k] = {"cmAP": b12.cmap(S[k][m], Y[m])[0],
                    **{f"cmAP_{t}": b12.cmap(S[k][m], Y[m], np.flatnonzero(tax4 == t))[0] for t in TAXA4}}
        if s != "val":
            bt = b12.bootstrap(S["A"][m], S["A+F"][m], Y[m], files[m], rng)
            r["A+F_minus_A"] = {"diff": r["A+F"]["cmAP"] - r["A"]["cmAP"], "ci95": bt["B_minus_A_ci95"],
                                "P>0": bt["P(B>A)"]}
        res[s] = r; log(f"{s} " + json.dumps(r, default=float))
    d, rd = res["test"]["A+F_minus_A"], res["test_region"]["A+F_minus_A"]
    res["PASS"] = bool(d["diff"] >= 0.01 and d["ci95"][0] > 0 and rd["diff"] >= -0.01)
    log(f"PASS={res['PASS']}")
    (out / "metrics.json").write_text(json.dumps(res, indent=2, default=float))
    log("DONE")


if __name__ == "__main__":
    main(*(Path(a) for a in sys.argv[1:6]))
