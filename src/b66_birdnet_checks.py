"""Doc 48 WP3: is "call branch + BirdNET > either alone" real?

For a call-score dir (V5 kind) + the BirdNET dir (BN kind), fixed lam = 0.1 for every candidate:
  NONE, V5, BN(orig: NaN -> P), BN(mapped only: NaN -> 0), V5+BN orig, V5+BN mapped, V5+BN mapped SHUFFLED
  (BirdNET scores permuted across windows within each species and split, seed 1404).
Reports test / test_region cmAP, differences with CI, combined minus best single, per-species drivers.
Rules (doc 48): REAL INTERACTION if (mapped, lam 0.1) combined - best single >= +0.01 with CI lo > 0 and the
shuffled combined gain over V5 <= +0.005; ARTEFACT if shuffled keeps >= half the combined gain over V5.

Usage: python b66_birdnet_checks.py <repo> <team_baselines_dir> <learned_fusion_dir> <v5_dir> <bn_dir> <out_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import b12_team_baselines as b12  # noqa: E402
import b64_fitlib as L  # noqa: E402

LAM = 0.1


def main(repo, tdir, lfdir, vdir, bdir, out):
    out.mkdir(parents=True, exist_ok=True)
    B = L.Base(repo, tdir, lfdir); rng = np.random.default_rng(L.SEED)
    v5 = B.kind(vdir, "V5", fill="P")
    bo = B.kind(bdir, "BN", fill="P")
    bm = B.kind(bdir, "BN", fill=None)
    mapped = ~np.isnan(bm[0][B.sp["test"]]).all(0)
    bm = tuple(np.where(np.isnan(a), 0.0, a) for a in bm)
    sh = []
    prng = np.random.default_rng(L.SEED)
    for a in bm:
        a2 = a.copy()
        for s in ["train", "val", "test", "test_region"]:
            r = np.flatnonzero(B.sp[s])
            for j in np.flatnonzero(mapped):
                a2[r, j] = a[prng.permutation(r), j]
        sh.append(a2)
    cands = {"NONE": [], "V5": list(v5), "BN_orig": list(bo), "BN_mapped": list(bm),
             "V5+BN_orig": list(v5) + list(bo), "V5+BN_mapped": list(v5) + list(bm), "V5+BN_mapped_SHUFFLED": list(v5) + sh}
    S = {}
    for c, ex in cands.items():
        v, s_, _ = L.fit(B, ex, [LAM])[LAM]; S[c] = s_
        print(f"{c}: val {v:.4f} test {L.cm(B, s_, 'test'):.4f} region {L.cm(B, s_, 'test_region'):.4f}", flush=True)
    res = {"lam": LAM, "n_mapped_species": int(mapped.sum()), "cands": {}}
    for c in cands:
        r = {s: L.cm(B, S[c], s) for s in ["val", "test", "test_region"]}
        r["birds_test"] = L.cm(B, S[c], "test", np.flatnonzero(B.taxon == "Aves"))
        if c != "NONE":
            r["minus_NONE"] = {s: L.diff(B, S["NONE"], S[c], s, rng) for s in ["test", "test_region"]}
        res["cands"][c] = r
    for v in ["orig", "mapped"]:
        comb, b_ = f"V5+BN_{v}", f"BN_{v}"
        single = max(["V5", b_], key=lambda c: res["cands"][c]["test"])
        res[f"combined_minus_best_single_{v}"] = {"best_single": single, **L.diff(B, S[single], S[comb], "test", rng)}
    g_c = res["cands"]["V5+BN_mapped"]["test"] - res["cands"]["V5"]["test"]
    g_s = res["cands"]["V5+BN_mapped_SHUFFLED"]["test"] - res["cands"]["V5"]["test"]
    res["gain_over_V5"] = {"combined": g_c, "shuffled": g_s}
    cb = res["combined_minus_best_single_mapped"]
    real = cb["diff"] >= 0.01 and cb["ci95"][0] > 0 and g_s <= 0.005
    art = g_c > 0 and g_s >= 0.5 * g_c
    res["decision"] = "REAL INTERACTION" if real else ("ARTEFACT" if art else "NOT ESTABLISHED")
    # per-species drivers on test: combined (mapped) minus V5 and minus BN_mapped
    m = B.sp["test"]; Ym = B.Y[m]; rows = []
    for j in np.flatnonzero(Ym.sum(0) > 0):
        ap = lambda X: b12._ap(Ym[:, j], X[m][:, j])
        rows.append((B.vocab.species_name.iloc[j], B.taxon[j], bool(mapped[j]), int(Ym[:, j].sum()), ap(S["NONE"]),
                     ap(S["V5"]), ap(S["BN_mapped"]), ap(S["V5+BN_mapped"])))
    D = pd.DataFrame(rows, columns=["species", "taxon", "birdnet_mapped", "n_pos", "NONE", "V5", "BN", "V5_BN"])
    D["comb_minus_V5"] = D.V5_BN - D.V5; D["comb_minus_BN"] = D.V5_BN - D.BN
    D["superadd"] = (D.V5_BN - D.NONE) - ((D.V5 - D.NONE) + (D.BN - D.NONE))
    D.sort_values("superadd", ascending=False).to_csv(out / "per_species_test.csv", index=False)
    res["per_species"] = {"superadd_sum_by_taxon": D.groupby("taxon").superadd.sum().round(3).to_dict(),
                          "superadd_sum_by_mapped": D.groupby("birdnet_mapped").superadd.sum().round(3).to_dict(),
                          "top10": D.sort_values("superadd", ascending=False).head(10)[["species", "taxon", "n_pos", "superadd"]]
                          .round(3).to_dict("records")}
    print(json.dumps({k: v for k, v in res.items() if k != "cands"}, indent=1, default=float))
    print("DECISION:", res["decision"])
    (out / "metrics.json").write_text(json.dumps(res, indent=2, default=float))


if __name__ == "__main__":
    main(*(Path(a) for a in sys.argv[1:7]))
