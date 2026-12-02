"""Re-score saved S_*.npy on doc 56's species set (B.inf), with bootstrap diffs. Post hoc metric fix for docs 57 A4/A6.
Usage: python b87_rescore_inf.py <repo> <tdir> <lfdir> <res_dir> [<res_dir> ...]"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import b64_fitlib as L  # noqa: E402
repo, tdir, lfdir = sys.argv[1:4]
B = L.Base(Path(repo), Path(tdir), Path(lfdir)); c = np.flatnonzero(B.inf)
for d in sys.argv[4:]:
    print("==", d); S = {f.stem[2:]: np.load(f).astype(np.float64) for f in sorted(Path(d).glob("S_*.npy"))}
    for nm, s in S.items():
        rng = np.random.default_rng(L.SEED)
        dn = L.diff(B, S["NONE"], s, "test", rng, c) if nm != "NONE" else {"diff": 0, "ci95": [0, 0]}
        dd = {}
        for ref in ["L1_D", "L3_D"]:
            if ref in S and nm != ref and nm[:2] == ref[:2]:
                dd = L.diff(B, S[ref], s, "test", np.random.default_rng(L.SEED), c); dd["ref"] = ref
        print(f"{nm:8s} val {L.cm(B, s, 'val', c):.4f} test {L.cm(B, s, 'test', c):.4f} region {L.cm(B, s, 'test_region', c):.4f}"
              f" | -NONE {dn['diff']:+.4f} {np.round(dn['ci95'], 3).tolist()}"
              + (f" | -{dd['ref']} {dd['diff']:+.4f} {np.round(dd['ci95'], 3).tolist()} region {L.diff(B, S[dd['ref']], s, 'test_region', np.random.default_rng(L.SEED), c)['diff']:+.4f}" if dd else ""), flush=True)
