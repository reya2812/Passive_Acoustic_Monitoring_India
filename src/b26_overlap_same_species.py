"""Overlap analysis on the final system (doc 11), with a focus on calls of the SAME species overlapping.

For every labelled (window, species) pair in test / test_region, the boxes of that species in that window are put
in one of these groups:
  single          one call
  repeated        >= 2 calls, none overlapping in time
  same_time       >= 2 calls overlap in time (> 0.05 s, the team's rule); frequency bands disjoint (both annotated)
  same_time_freq  overlap in time AND frequency (both bands annotated)
  same_time_fq?   overlap in time, at least one band not annotated (mostly frogs)
`nested_only` marks overlap groups where every overlapping pair is one box fully inside another in time, i.e. a
long "bout" box drawn around individual call boxes, not two animals.
`n_simul` is the largest number of that species' calls active at the same instant: a lower bound on how many animals
are calling, because Type A labels can miss calls.

Reported per group (and taxon): recall at the system's global threshold, mean calibrated probability, and how often
the true species ranks first in its window. Also: whether the system's score rises with the call count (Spearman,
within species), i.e. whether a count could be read off a presence score at all, and window-level metrics by the
team's cross-species overlap_type, for comparison.

Usage: python b26_overlap_same_species.py <repo_preprocessing_dir> <name_map.csv> <boxes.csv> <cal_dir> <out_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).parent))
import b12_team_baselines as b12  # noqa: E402

EVAL = ["test", "test_region"]
T_OV = 0.05


def group_calls(b):
    """b: boxes of one species in one window (t0, t1, f0, f1, fa) -> (group, n_calls, n_simul)."""
    r = b[["t0", "t1", "f0", "f1", "fa"]].to_numpy()
    n = len(r)
    if n == 1:
        return "single", 1, 1, False
    # same 0.05 s rule as the grouping: a call counts at instant t only if it lasts at least T_OV beyond t
    simul = max(int(((r[:, 0] <= t) & (r[:, 1] >= t + T_OV)).sum()) for t in r[:, 0])
    lvl = 0  # 0 none, 1 time only, 2 time + freq unknown, 3 time + freq
    nested_only = True  # every overlapping pair is one box inside the other in time (a bout box around calls)
    for i in range(n):
        for j in range(i + 1, n):
            if min(r[i, 1], r[j, 1]) - max(r[i, 0], r[j, 0]) <= T_OV:
                continue
            inside = lambda a, b: r[a, 0] >= r[b, 0] - 0.01 and r[a, 1] <= r[b, 1] + 0.01
            nested_only &= bool(inside(i, j) or inside(j, i))
            if not (r[i, 4] and r[j, 4]):
                lvl = max(lvl, 2)
            elif min(r[i, 3], r[j, 3]) - max(r[i, 2], r[j, 2]) > 0:
                lvl = 3
            else:
                lvl = max(lvl, 1)
    return (["repeated", "same_time", "same_time_fq?", "same_time_freq"][lvl], n, max(simul, 1),
            bool(lvl > 0 and nested_only))


def main(repo, map_csv, boxes_csv, cdir, out):
    out.mkdir(parents=True, exist_ok=True)
    W, Y, vocab = b12.load_windows(repo)
    wid = W["window_id"].to_numpy().astype(str)
    zc = np.load(cdir / "scores.npz")
    assert (zc["window_id"] == wid).all()
    Z = zc["Fusion_A_cal"].astype(np.float32)
    pg = json.loads((cdir / "metrics.json").read_text())["Fusion_A_global_p"]
    th = float(np.log(pg / (1 - pg)))
    nm = pd.read_csv(map_csv, dtype={"perch_idx": str})
    pidx = dict(zip(nm["class_key"], nm["perch_idx"].fillna("")))
    has_p = np.array([bool(pidx.get(k, "")) for k in vocab["species_key"]])
    seen = Y[(W["split"] == "train").to_numpy()].sum(0) > 0
    info = seen | has_p
    cidx = {int(k): i for i, k in enumerate(vocab["species_key"])}
    fa = pd.read_csv(boxes_csv, usecols=["box_id", "freq_annotated"]).set_index("box_id")["freq_annotated"]
    wb = pd.read_csv(repo / "data/processed/window_boxes.csv",
                     usecols=["window_id", "box_id", "t0", "t1", "f0", "f1", "species_key", "taxon_class"])
    ev = W["split"].isin(EVAL).to_numpy()
    row_of = pd.Series(np.arange(len(W)), index=wid)
    wb = wb[wb["window_id"].isin(set(wid[ev]))].copy()
    wb["fa"] = wb["box_id"].map(fa).fillna(False).astype(bool)
    wb["j"] = wb["species_key"].map(lambda k: cidx.get(int(k), -1) if pd.notna(k) else -1)
    wb = wb[wb["j"] >= 0]
    rows = []
    for (w, j), b in wb.groupby(["window_id", "j"]):
        i = row_of[w]
        if Y[i, j] != 1:
            continue
        g, n, ns, nest = group_calls(b)
        z = Z[i]
        rows.append({"window_id": w, "split": W["split"].iat[i], "file": W["file"].iat[i], "j": j,
                     "species": vocab["species_name"][j].split(" (")[0], "taxon": vocab["taxon_class"][j],
                     "informative": bool(info[j]), "group": g, "n_calls": n, "n_simul": ns, "nested_only": nest,
                     "n_species_in_window": int(Y[i].sum()), "window_overlap_type": W["overlap_type"].iat[i],
                     "prob": float(1 / (1 + np.exp(-z[j]))), "hit": bool(z[j] > th),
                     "rank": int((z > z[j]).sum()) + 1})
    P = pd.DataFrame(rows)
    P.to_csv(out / "pairs.csv", index=False)
    Pi = P[P.informative]
    order = ["single", "repeated", "same_time", "same_time_freq", "same_time_fq?"]

    def summ(d):
        return pd.Series({"pairs": len(d), "windows": d.window_id.nunique(), "species": d.j.nunique(),
                          "recall": d.hit.mean(), "mean_prob": d.prob.mean(), "rank1": (d["rank"] == 1).mean(),
                          "simul>=2": (d.n_simul >= 2).mean(), "max_simul": d.n_simul.max()})

    by_group = Pi.groupby(["split", "group"]).apply(summ).reindex(order, level=1)
    by_group_tax = Pi[Pi.taxon.isin(b12.TAXA)].groupby(["split", "taxon", "group"]).apply(summ)
    by_simul = Pi.assign(simul=Pi.n_simul.clip(upper=4).astype(str).str.replace("4", "4+")).groupby(
        ["split", "simul"]).apply(summ)
    by_group.round(3).to_csv(out / "by_group.csv")
    by_group_tax.round(3).to_csv(out / "by_group_taxon.csv")
    by_simul.round(3).to_csv(out / "by_simultaneous_calls.csv")

    # Does the presence score carry count information? Spearman(prob, n_calls) within species, then median.
    cnt = {}
    for s in EVAL:
        rhos = []
        for j, d in Pi[Pi.split == s].groupby("j"):
            if len(d) >= 20 and d.n_calls.nunique() > 1:
                rhos.append(spearmanr(d.prob, d.n_calls)[0])
        cnt[s] = {"n_species": len(rhos), "median_rho": float(np.nanmedian(rhos)) if rhos else np.nan,
                  "iqr": [float(np.nanpercentile(rhos, 25)), float(np.nanpercentile(rhos, 75))] if rhos else None}

    # Window level by the team's cross-species overlap_type (informative columns), for comparison.
    cols = np.flatnonzero(info)
    wl = []
    for s in EVAL:
        m = (W["split"] == s).to_numpy()
        for ot in ["none", "same_class_only", "time_only", "time_freq"]:
            mm = m & (W["overlap_type"] == ot).to_numpy()
            if not mm.any():
                continue
            D = Z[mm][:, cols] > th; Yc = Y[mm][:, cols] == 1
            tp, fp, fn = (D & Yc).sum(), (D & ~Yc).sum(), (~D & Yc).sum()
            p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
            wl.append({"split": s, "overlap_type": ot, "windows": int(mm.sum()), "precision": p, "recall": r,
                       "F1": 2 * p * r / max(p + r, 1e-12)})
    pd.DataFrame(wl).round(3).to_csv(out / "by_window_overlap_type.csv", index=False)

    ov = Pi[Pi.group.str.startswith("same_time")]
    res_nested = {s: {"overlap_pairs": int((ov.split == s).sum()),
                      "nested_only": int(ov[ov.split == s].nested_only.sum())} for s in EVAL}
    res = {"global_p": pg, "same_species_overlap_nested": res_nested, "pairs": int(len(P)), "pairs_informative": int(len(Pi)), "count_signal": cnt,
           "share_simul2": {s: float((Pi[Pi.split == s].n_simul >= 2).mean()) for s in EVAL},
           "windows_with_same_species_overlap": {
               s: int(Pi[(Pi.split == s) & Pi.group.str.startswith("same_time")].window_id.nunique()) for s in EVAL},
           "windows_with_labels": {s: int(Pi[Pi.split == s].window_id.nunique()) for s in EVAL}}
    (out / "metrics.json").write_text(json.dumps(res, indent=2, default=float))
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(by_group.round(3)); print(by_simul.round(3)); print(by_group_tax.round(3))
        print(pd.DataFrame(wl).round(3)); print(json.dumps(res, indent=1, default=float))
    print("DONE", flush=True)


if __name__ == "__main__":
    main(*(Path(a) for a in sys.argv[1:6]))
