"""Pilot 3 (doc 12): can genus/family-level outputs find species never seen in training?

Heads: one-vs-rest logistic regression (Baseline A's solver, standardisation and L2 = 0.1) on the cached
Perch embeddings, with genus-level and family-level targets. A genus/family is present in a window if any
box in it (species, subspecies or genus/family-only) belongs to it. Only genera/families with a train
positive get a head.

For each test species unseen in training (species level), with genus g and family f:
  AP of the g-head (resp. f-head) at finding the windows that contain the species, where windows that
  contain other members of g (resp. f) but not the species are dropped (no credit for detecting a sibling).
  chance = prevalence among the kept windows.
Comparators: Perch's genus score (max Perch logit over its labels in genus g; Perch labels are scientific
names) and Perch's own species logit where Perch has the species.

Usage: python b21_taxonomy_pilot.py <repo_preprocessing_dir> <features_dir> <name_map.csv> <out_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).parent))
import b12_team_baselines as b12  # noqa: E402
from b04_baseline1 import fit_logreg  # noqa: E402

L2 = 0.1
SPLITS = b12.SPLITS


def main(repo, feat, map_csv, out):
    out.mkdir(parents=True, exist_ok=True)
    W, Y, vocab = b12.load_windows(repo)
    nm = pd.read_csv(map_csv, dtype={"perch_idx": str})
    pidx = dict(zip(nm["class_key"], nm["perch_idx"].fillna("")))
    perch_cols = sorted({int(i) for s in [pidx.get(k, "") for k in vocab["species_key"]] if s for i in s.split("|")})
    emb, _, _ = b12.load_A(feat, W, perch_cols)
    sp = {s: (W["split"] == s).to_numpy() for s in SPLITS}
    tr, va = sp["train"], sp["val"]
    mu, sd = emb[tr].mean(0), emb[tr].std(0) + 1e-6
    X = ((emb - mu) / sd).astype(np.float32); del emb

    # genus / family labels from the same box table the team windows use
    sys.path.insert(0, str(repo))
    from pam.common import load_config
    from pam.augment import IENWindows
    cfg = load_config(str(repo / "config.yaml"))
    bx_of = {}
    for s in SPLITS:
        ds = IENWindows(cfg, s, mix=None)
        for w in ds.W["window_id"]:
            bx_of[w] = ds.boxes(w)
    boxes = pd.read_csv(repo / "data/processed/boxes_a.csv", low_memory=False,
                        usecols=["box_id", "genus", "family", "genus_key", "family_key", "canonical_name", "is_species", "rank"])
    gname = boxes.dropna(subset=["genus_key"]).drop_duplicates("genus_key").set_index("genus_key")["genus"].to_dict()
    fname = boxes.dropna(subset=["family_key"]).drop_duplicates("family_key").set_index("family_key")["family"].to_dict()
    gk_rows, fk_rows = [], []
    for w in W["window_id"]:
        b = bx_of[w]
        gk_rows.append(set(b["genus_key"].dropna().astype(int)) if len(b) else set())
        fk_rows.append(set(b["family_key"].dropna().astype(int)) if len(b) else set())
    trn = np.flatnonzero(tr)
    genera = sorted(set().union(*[gk_rows[i] for i in trn]))
    families = sorted(set().union(*[fk_rows[i] for i in trn]))
    def mh(rows, keys):
        ix = {k: j for j, k in enumerate(keys)}; M = np.zeros((len(rows), len(keys)), np.int8)
        for i, r in enumerate(rows):
            for k in r:
                if k in ix:
                    M[i, ix[k]] = 1
        return M
    YG, YF = mh(gk_rows, genera), mh(fk_rows, families)
    print(f"genus heads {len(genera)}, family heads {len(families)}", flush=True)

    heads = {}
    for name, YY in [("genus", YG), ("family", YF)]:
        Wt, b, r = fit_logreg(X[tr], YY[tr], L2)
        heads[name] = X @ Wt + b
        print(name, "fit", int(r.nit), bool(r.success), "val cmAP", round(b12.cmap(heads[name][va], YY[va])[0], 3),
              "test cmAP", round(b12.cmap(heads[name][sp['test']], YY[sp['test']])[0], 3), flush=True)

    # Perch genus scores: full logits for the evaluation splits
    ev = sp["test"] | sp["test_region"]
    pos = pd.Series(np.arange(len(W)), index=W["window_id"])
    labels = pd.read_csv(Path("models/perch_v2_onnx/labels.csv"))["inat2024_fsd50k"].astype(str).to_numpy()
    lab_genus = np.array([s.split(" ")[0] for s in labels])
    ev_rows = np.flatnonzero(ev); ev_pos = np.full(len(W), -1); ev_pos[ev_rows] = np.arange(len(ev_rows))
    LGe = np.full((len(ev_rows), len(labels)), np.nan, np.float16)
    for f in sorted(feat.glob("A_shard*_part*.npz")):
        if f.name.endswith(".tmp.npz"):
            continue
        z = np.load(f, allow_pickle=True)
        r = pos[z["ids"]].to_numpy(); m = ev[r]
        LGe[ev_pos[r[m]]] = z["logits"][m]
    assert not np.isnan(LGe[:, 0]).any()

    taxon = vocab["taxon_class"].to_numpy()
    seen = Y[tr].sum(0) > 0
    sk2g = boxes.set_index("canonical_name")
    rows = []
    for s in ["test", "test_region"]:
        m = np.flatnonzero(sp[s])
        for j in np.flatnonzero(~seen & (Y[m].sum(0) > 0)):
            vk = vocab.iloc[j]
            g, f = vk["genus_key"], vk["family_key"]
            y = Y[m, j]
            row = {"split": s, "species": vk["species_name"].split(" (")[0], "taxon": taxon[j], "n_pos": int(y.sum()),
                   "genus": gname.get(g), "family": fname.get(f)}
            for lvl, keys, rowsets, H in [("genus", genera, gk_rows, heads["genus"]), ("family", families, fk_rows, heads["family"])]:
                key = g if lvl == "genus" else f
                if pd.isna(key) or int(key) not in keys:
                    row[f"{lvl}_head"] = False; continue
                row[f"{lvl}_head"] = True
                c = keys.index(int(key))
                sib = np.array([int(key) in rowsets[i] for i in m]) & (y == 0)
                keep = ~sib
                row[f"{lvl}_AP"] = float(average_precision_score(y[keep], H[m][keep, c]))
                row[f"{lvl}_chance"] = float(y[keep].mean())
                row[f"{lvl}_n_sibling_windows_dropped"] = int(sib.sum())
                if lvl == "genus":
                    pl = np.flatnonzero(lab_genus == gname.get(g))
                    if len(pl):
                        row["perch_genus_AP"] = float(average_precision_score(y[keep], LGe[ev_pos[m]][keep][:, pl].astype(np.float32).max(1)))
                        row["perch_genus_labels"] = int(len(pl))
            pj = pidx.get(vk["species_key"], "")
            if pj:
                row["perch_species_AP"] = float(average_precision_score(y, LGe[ev_pos[m]][:, [int(i) for i in pj.split("|")]].astype(np.float32).max(1)))
            rows.append(row)
    R = pd.DataFrame(rows)
    R.round(3).to_csv(out / "unseen_species.csv", index=False)
    print(R.round(3).to_string(), flush=True)
    t = R[R.split == "test"]
    fam = t[t["family_head"]]
    gen = t[t["genus_head"]]
    res = {"genus_heads": len(genera), "family_heads": len(families),
           "test_family": {"n": int(len(fam)), "median_AP": float(fam["family_AP"].median()) if len(fam) else None,
                           "n_beat_chance": int((fam["family_AP"] > fam["family_chance"]).sum()),
                           "n_beat_2x_chance": int((fam["family_AP"] > 2 * fam["family_chance"]).sum())},
           "test_genus": {"n": int(len(gen)), "median_AP": float(gen["genus_AP"].median()) if len(gen) else None,
                          "n_beat_chance": int((gen["genus_AP"] > gen["genus_chance"]).sum()),
                          "median_perch_genus_AP": float(gen["perch_genus_AP"].median()) if "perch_genus_AP" in gen and gen["perch_genus_AP"].notna().any() else None}}
    print(res, flush=True)
    (out / "metrics.json").write_text(json.dumps(res, indent=2, default=float))
    print("DONE", flush=True)


if __name__ == "__main__":
    main(*(Path(a) for a in sys.argv[1:5]))
