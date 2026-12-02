"""Species-wise and family-wise breakdown of the final system (doc 11: Fusion(A) + hierarchical Platt + global p).

The final system is not retrained here; the script only reads saved scores.
- Species table: AP of the system, of Perch logits alone and of head A alone, plus precision / recall / F1 at the
  system's global threshold. Threshold metrics are reported only for informative columns (seen in train, or with a
  Perch logit), as in docs 11 and 13.
- Family and taxon tables: macro AP over the species that have test positives, with a 95% CI from a bootstrap over
  recordings (500, seed 1404), and pooled precision / recall / F1 at the threshold.

Usage: python b25_breakdown.py <repo_preprocessing_dir> <name_map.csv> <boxes.csv> <team_scores_dir> <cal_dir> <out_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).parent))
import b12_team_baselines as b12  # noqa: E402

N_BOOT, SEED = 500, 1404
EVAL = ["test", "test_region"]


def ap(y, s, w=None):
    return average_precision_score(y, s, sample_weight=w) if 0 < y.sum() < len(y) else np.nan


def species_ap_boot(Z, Y, cols, files, rng):
    """Per-species AP for each bootstrap resample of recordings -> array (N_BOOT, len(cols))."""
    uf, inv = np.unique(files, return_inverse=True)
    out = np.full((N_BOOT, len(cols)), np.nan)
    for b in range(N_BOOT):
        w = np.bincount(rng.integers(len(uf), size=len(uf)), minlength=len(uf))[inv].astype(float)
        keep = w > 0
        for k, j in enumerate(cols):
            y = Y[keep, j]
            if 0 < y.sum() < len(y):
                out[b, k] = average_precision_score(y, Z[keep, j], sample_weight=w[keep])
    return out


def pooled(D, Y, cols):
    tp = int((D[:, cols] & (Y[:, cols] == 1)).sum()); fp = int((D[:, cols] & (Y[:, cols] == 0)).sum())
    fn = int((~D[:, cols] & (Y[:, cols] == 1)).sum())
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "F1": 2 * p * r / max(p + r, 1e-12)}


def main(repo, map_csv, boxes_csv, tdir, cdir, out):
    out.mkdir(parents=True, exist_ok=True)
    W, Y, vocab = b12.load_windows(repo)
    wid = W["window_id"].to_numpy().astype(str)
    zc, zt = np.load(cdir / "scores.npz"), np.load(tdir / "scores.npz")
    assert (zc["window_id"] == wid).all() and (zt["window_id"] == wid).all()
    S = {"system": zc["Fusion_A_cal"].astype(np.float32), "Perch": zt["Perch_logits"].astype(np.float32),
         "A": zt["A"].astype(np.float32)}
    pg = json.loads((cdir / "metrics.json").read_text())["Fusion_A_global_p"]
    th = float(np.log(pg / (1 - pg)))
    nm = pd.read_csv(map_csv, dtype={"perch_idx": str})
    pidx = dict(zip(nm["class_key"], nm["perch_idx"].fillna("")))
    has_p = np.array([bool(pidx.get(k, "")) for k in vocab["species_key"]])
    sp = {s: (W["split"] == s).to_numpy() for s in b12.SPLITS}
    n_train = Y[sp["train"]].sum(0)
    seen = n_train > 0
    info = seen | has_p
    bx = pd.read_csv(boxes_csv, usecols=["species_key", "canonical_name", "taxon_class", "order", "family"])
    bx = bx.drop_duplicates("species_key").set_index("species_key")
    fam = vocab["species_key"].map(bx["family"]).fillna("(unknown)").to_numpy()
    order = vocab["species_key"].map(bx["order"]).fillna("(unknown)").to_numpy()
    name = vocab["species_key"].map(bx["canonical_name"]).fillna(vocab["species_name"]).to_numpy()
    taxon = vocab["taxon_class"].to_numpy()
    files = W["file"].to_numpy()
    res = {"global_p": pg, "splits": {}}
    sp_rows, fam_rows, tax_rows = [], [], []
    for s in EVAL:
        m = sp[s]
        Ys, Zs, f = Y[m], S["system"][m], files[m]
        D = Zs > th
        npos = Ys.sum(0)
        nrec = np.array([len(np.unique(f[Ys[:, j] == 1])) for j in range(Ys.shape[1])])
        for j in np.flatnonzero(npos > 0):
            r = {"split": s, "species": name[j], "species_key": int(vocab["species_key"][j]), "taxon": taxon[j],
                 "order": order[j], "family": fam[j], "n_train_windows": int(n_train[j]), "n_test_windows": int(npos[j]),
                 "n_test_recordings": int(nrec[j]), "seen_in_train": bool(seen[j]), "perch_has_class": bool(has_p[j]),
                 "AP_system": ap(Ys[:, j], Zs[:, j]),
                 "AP_Perch": ap(Ys[:, j], S["Perch"][m, j]) if has_p[j] else np.nan,
                 "AP_headA": ap(Ys[:, j], S["A"][m, j]) if seen[j] else np.nan}
            if info[j]:
                r.update({k: v for k, v in pooled(D, Ys, [j]).items()})
            sp_rows.append(r)
        cols = np.flatnonzero(npos > 0)
        rng = np.random.default_rng(SEED)
        B = species_ap_boot(Zs, Ys, cols, f, rng)
        print(s, "bootstrap done", flush=True)
        groups = [("family", fam), ("taxon", np.where(np.isin(taxon, b12.TAXA), taxon, "other"))]
        for level, lab in groups:
            for g in sorted(set(lab[cols])):
                k = np.flatnonzero(lab[cols] == g)
                c = cols[k]
                ci = np.nanmean(B[:, k], 1)
                ic = c[info[c]]
                row = {"split": s, "level": level, "group": g, "taxon": taxon[c[0]], "n_species": len(c),
                       "n_test_windows": int(npos[c].sum()),
                       "macroAP_system": float(np.nanmean([ap(Ys[:, j], Zs[:, j]) for j in c])),
                       "ci_lo": float(np.nanpercentile(ci, 2.5)), "ci_hi": float(np.nanpercentile(ci, 97.5)),
                       "macroAP_Perch": float(np.nanmean([ap(Ys[:, j], S["Perch"][m, j]) for j in c if has_p[j]]))
                       if has_p[c].any() else np.nan,
                       "macroAP_headA": float(np.nanmean([ap(Ys[:, j], S["A"][m, j]) for j in c if seen[j]]))
                       if seen[c].any() else np.nan,
                       "n_species_no_signal": int((~info[c]).sum())}
                if len(ic):
                    row.update(pooled(D, Ys, ic))
                (fam_rows if level == "family" else tax_rows).append(row)
        res["splits"][s] = {"cmAP_system": b12.cmap(Zs, Ys)[0], "n_species_with_positives": int(len(cols)),
                            **pooled(D, Ys, np.flatnonzero(info))}
        print(s, json.dumps(res["splits"][s], default=float), flush=True)
    pd.DataFrame(sp_rows).round(4).to_csv(out / "per_species.csv", index=False)
    pd.DataFrame(fam_rows).round(4).to_csv(out / "per_family.csv", index=False)
    pd.DataFrame(tax_rows).round(4).to_csv(out / "per_taxon.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(res, indent=2, default=float))
    print("DONE", flush=True)


if __name__ == "__main__":
    main(*(Path(a) for a in sys.argv[1:7]))
