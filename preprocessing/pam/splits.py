"""Stage 2: leakage-free splits (plan A10, B5, N5), fixed once and inherited by everything downstream.

Unit = whole contributor (strict default). A contributor shares recorder, habitat and annotation habits
across all their files, so even contributor x state can leak. Holdout states go to `test_region` for the
Western Ghats -> other region transfer test. Remaining groups are assigned greedily so each split gets
its target share of strong boxes, with species coverage in train maximised."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .common import load_table, out, save_table


def make_splits(cfg):
    sc = cfg["splits"]
    rng = np.random.default_rng(sc["seed"])
    files = load_table(out(cfg, "files"))
    boxes = load_table(out(cfg, "boxes_a"))

    if sc["group_by"] == "contributor_state":
        files["group"] = files["contributor"] + "|" + files["state"]
    else:
        files["group"] = files["contributor"]

    # Teams that hold nearly all of a taxon (e.g. frogs) are split by recording night instead of as a whole,
    # otherwise one split gets all of that taxon's species. Same site can then appear in two splits: say so in reports.
    for g in sc.get("date_grouped_contributors") or []:
        m = files["group"] == g
        files.loc[m, "group"] = files.loc[m, "group"] + "|" + files.loc[m, "date"].astype(str)

    hold = {s.lower() for s in sc.get("holdout_states") or []}
    files["split"] = None
    files.loc[files["state"].isin(hold), "split"] = "test_region"
    # A contributor who recorded in a held-out state is removed from the other splits entirely
    # (same person, same device), unless that would leave nothing to train on.
    held_groups = set(files.loc[files["split"] == "test_region", "group"])
    files.loc[files["group"].isin(held_groups) & files["split"].isna(), "split"] = "test_region"

    bx = boxes.merge(files[["file", "group"]], on="file")
    g_boxes = bx.groupby("group").size()
    g_species = bx[bx["is_species"]].groupby("group")["species_key"].agg(set)
    g_dur = files.groupby("group")["duration_s"].sum()

    free = list(files.loc[files["split"].isna(), "group"].unique())
    tgt = sc["fractions"]
    K = list(tgt)                                        # train, val, test
    iv, it, itr = K.index("val"), K.index("test"), K.index("train")
    taxa = sc.get("require_taxa") or ["Aves", "Amphibia", "Mammalia", "Insecta"]
    min_b = sc.get("require_min_boxes", 50)
    mu = sc.get("species_weight", 3.0)

    # Assign whole groups to splits so that (a) every taxon gets about its target share of boxes in every split,
    # (b) each taxon has >= min_b boxes in val and test, (c) few val/test species are unseen in train.
    # Plain greedy on box counts put almost all birds in train; this local search (seeded, deterministic) fixes that.
    cnt = (bx[bx["group"].isin(free)].assign(taxon_class=lambda d: d["taxon_class"].fillna("unknown"))
           .pivot_table(index="group", columns="taxon_class", values="box_id", aggfunc="count", fill_value=0)
           .reindex(index=free, columns=taxa, fill_value=0))
    N = cnt.to_numpy(float)                              # groups x taxa
    T = np.maximum(N.sum(axis=0), 1.0)
    species = [g_species.get(g, set()) for g in free]
    tg = np.array([tgt[k] for k in K], float)

    def score(a):
        L = np.zeros((len(K), len(taxa)))
        np.add.at(L, a, N)
        c = (((L / T) / tg[:, None] - 1.0) ** 2).sum()
        c += 10.0 * sum(L[k, t] < min_b for k in (iv, it) for t in range(len(taxa)))
        sets = [set().union(*[species[i] for i in np.flatnonzero(a == k)]) for k in range(len(K))]
        un = sum(len(sets[k] - sets[itr]) for k in (iv, it))
        tot = sum(len(sets[k]) for k in (iv, it))
        return c + mu * un / max(tot, 1)

    movable = np.flatnonzero(N.sum(axis=1) > 0)          # groups with no strong boxes stay in train
    srng = np.random.default_rng(sc["seed"])
    best = None
    for _ in range(sc.get("search_restarts", 6)):
        a = np.full(len(free), itr)
        a[movable] = srng.choice(len(K), size=len(movable), p=tg / tg.sum())
        cur = score(a)
        for _ in range(sc.get("search_iters", 4000)):
            i = srng.choice(movable)
            old = a[i]
            a[i] = srng.choice([k for k in range(len(K)) if k != old])
            new = score(a)
            if new <= cur:
                cur = new
            else:
                a[i] = old
        if best is None or cur < best[0]:
            best = (cur, a.copy())
    assign = {g: K[k] for g, k in zip(free, best[1])}
    files.loc[files["split"].isna(), "split"] = files["group"].map(assign)
    save_table(files, out(cfg, "files"))

    # ---- report
    bx = boxes.merge(files[["file", "split", "group", "state"]], on="file")
    print(bx.groupby("split").agg(boxes=("box_id", "size"), files=("file", "nunique"),
                                  contributors=("group", "nunique"), states=("state", "nunique")).to_string())
    print("\nfiles per split x source:\n", files.pivot_table(index="split", columns="source", values="file",
                                                              aggfunc="count", fill_value=0).to_string())
    tr = set(bx.loc[(bx["split"] == "train") & bx["is_species"], "species_key"])
    rows = []
    for k in ("val", "test", "test_region"):
        sp = set(bx.loc[(bx["split"] == k) & bx["is_species"], "species_key"])
        if sp:
            rows.append({"split": k, "species": len(sp), "unseen_in_train": len(sp - tr)})
    if rows:
        print("\nspecies coverage (unseen_in_train -> open-set / novel-species evaluation):")
        print(pd.DataFrame(rows).to_string(index=False))
    # leakage assertions
    assert files.groupby("group")["split"].nunique().max() == 1, "a contributor spans two splits"
    assert files.groupby("md5")["split"].nunique().max() == 1, "identical audio in two splits"
    split_teams = sc.get("date_grouped_contributors") or []
    print("\nleakage checks passed: every contributor group and every audio hash sits in exactly one split")
    if split_teams:
        print(f"note: {len(split_teams)} contributor team(s) are split by recording night (same recorders and sites can "
              "appear in train and val/test for these teams only)")
    # every main taxon must be present in val and test (needed to evaluate each taxon)
    need, min_b = sc.get("require_taxa") or [], sc.get("require_min_boxes", 50)
    tx = bx.assign(taxon_class=bx["taxon_class"].fillna("unknown")).pivot_table(
        index="split", columns="taxon_class", values="box_id", aggfunc="count", fill_value=0)
    print("\nboxes per split x taxon:\n", tx.to_string())
    missing = [(k, t) for k in ("val", "test") for t in need if k not in tx.index or t not in tx.columns or tx.loc[k, t] < min_b]
    if missing:
        raise SystemExit(f"Taxon requirement failed (need >= {min_b} boxes): {missing}. Adjust splits.date_grouped_contributors or the seed.")
