"""Doc 54 addition: PANNs mammal expert (dog, cat, human; doc 48 WP6) on top of the final two-branch model L3
(refit + robust-CRNN V5 per-call branch + BirdNET). Rule: KEEP if mammal test cmAP diff >= +0.01 with CI lo > 0.

Usage: python b76_l3_panns.py <repo> <team_baselines_dir> <learned_fusion_dir> <bn_dir> <v5_dir> <pn_dir> <out_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import b64_fitlib as L  # noqa: E402
import b12_team_baselines as b12  # noqa: E402
from b71_panns_mammals import MAP  # noqa: E402


def main():
    repo, tdir, lfdir, bdir, vdir, pdir, out = (Path(x) for x in sys.argv[1:8])
    out.mkdir(parents=True, exist_ok=True)
    B = L.Base(repo, tdir, lfdir); rng = np.random.default_rng(L.SEED)
    bn = list(B.kind(bdir, "BN", fill="P")); v5 = list(B.kind(vdir, "V5", fill="P"))
    pn = [np.nan_to_num(a, nan=0.0) for a in B.kind(pdir, "PN", fill=None)]
    sci = B.vocab.species_name.str.split().str[:2].str.join(" ").to_numpy()
    cols = {s: int(np.flatnonzero(sci == s)[0]) for s in MAP}
    mam = np.flatnonzero(B.taxon == "Mammalia"); allc = np.flatnonzero(B.inf)
    la, (va, Sa, _) = L.best(L.fit(B, v5 + bn))
    lb, (vb, Sb, _) = L.best(L.fit(B, v5 + bn + pn))
    print(f"L3 lam {la} val {va:.4f}; L3+PN lam {lb} val {vb:.4f}", flush=True)
    d = L.diff(B, Sa, Sb, "test", rng, mam)
    res = {"lam": {"L3": la, "L3+PN": lb},
           "mammals_test": {"without": L.cm(B, Sa, "test", mam), "with": L.cm(B, Sb, "test", mam), **d},
           "all_test": {"without": L.cm(B, Sa, "test", allc), "with": L.cm(B, Sb, "test", allc),
                        **L.diff(B, Sa, Sb, "test", rng, allc)},
           "region": L.diff(B, Sa, Sb, "test_region", rng, allc),
           "CSR_with_minus_without": L.csr_diff(B, Sb, Sa, rng),
           "per_species_test_AP": {s: [b12._ap(B.Y[B.sp["test"]][:, c], Sa[B.sp["test"]][:, c]),
                                       b12._ap(B.Y[B.sp["test"]][:, c], Sb[B.sp["test"]][:, c])]
                                   for s, c in cols.items() if B.Y[B.sp["test"]][:, c].sum() > 0},
           "calibrated": {"L3": L.calibrate(B, Sa, allc)["test"], "L3+PN": L.calibrate(B, Sb, allc)["test"]},
           "decision": "KEEP" if d["diff"] >= 0.01 and d["ci95"][0] > 0 else "NOT KEPT"}
    print(json.dumps(res, indent=1, default=float), flush=True)
    (out / "metrics.json").write_text(json.dumps(res, indent=2, default=float))
    print("DECISION:", res["decision"], "DONE", flush=True)


if __name__ == "__main__":
    main()
