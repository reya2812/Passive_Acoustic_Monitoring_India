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

    free = [g for g in files.loc[files["split"].isna(), "group"].unique()]
    rng.shuffle(free)
    # Groups with strong boxes first, largest first; groups with only B/bg files after, by duration.
    free.sort(key=lambda g: (-g_boxes.get(g, 0), -g_dur.get(g, 0)))
    tgt = sc["fractions"]
    tot_boxes = sum(g_boxes.get(g, 0) for g in free) or 1
    tot_dur = sum(g_dur.get(g, 0) for g in free) or 1
    load = {k: 0.0 for k in tgt}
    seen_train = set()
    assign = {}
    for g in free:
        w = g_boxes.get(g, 0) / tot_boxes if g_boxes.get(g, 0) else g_dur.get(g, 0) / tot_dur
        deficit = {k: (tgt[k] - load[k]) / tgt[k] for k in tgt}
        # Tie-break toward train when the group brings species train has not seen.
        new_sp = len(g_species.get(g, set()) - seen_train)
        if new_sp and deficit["train"] > -0.05:
            k = "train"
        else:
            k = max(deficit, key=deficit.get)
        assign[g] = k
        load[k] += w
        if k == "train":
            seen_train |= g_species.get(g, set())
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
    print("\nleakage checks passed: every contributor and every audio hash sits in exactly one split")
