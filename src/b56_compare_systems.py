"""Doc 36: compare two saved system score files (b47 scores_*.npz) on test / test_region, all species and birds,
with bootstrap over recordings (b12.bootstrap, 500, seed 1404). B minus A.
Usage: python b56_compare_systems.py <repo> <A.npz> <B.npz>
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import b12_team_baselines as b12

repo, fa, fb = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
W, Y, vocab = b12.load_windows(repo)
A, B = np.load(fa)["S"].astype(np.float64), np.load(fb)["S"].astype(np.float64)
files = W.file.to_numpy(); rng = np.random.default_rng(1404); res = {}
birds = np.flatnonzero(vocab.taxon_class.to_numpy() == "Aves")
for s in ["test", "test_region"]:
    m = (W.split == s).to_numpy()
    for nm, cols in [("all", None), ("birds", birds)]:
        a, n = b12.cmap(A[m], Y[m], cols); b, _ = b12.cmap(B[m], Y[m], cols)
        Ym = Y[m] if cols is None else Y[m][:, cols]
        Am = A[m] if cols is None else A[m][:, cols]; Bm = B[m] if cols is None else B[m][:, cols]
        bt = b12.bootstrap(Am, Bm, Ym, files[m], rng)
        res[f"{s}_{nm}"] = {"n_species": n, "A": a, "B": b, "diff": b - a, "ci95": bt["B_minus_A_ci95"]}
        print(f"{s:12s} {nm:5s} n={n:3d}  A {a:.4f}  B {b:.4f}  diff {b - a:+.4f} {np.round(bt['B_minus_A_ci95'], 3).tolist()}")
(fb.parent / f"compare_{fa.stem}_vs_{fb.stem}.json").write_text(json.dumps(res, indent=2, default=float))
