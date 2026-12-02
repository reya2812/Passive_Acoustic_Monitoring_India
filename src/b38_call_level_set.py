"""Meeting point 3: a clean call-level box set (outer bout boxes removed), saved for later detection work.

Rule (from doc 15): the team flags boxes that lie inside a longer box of the same class (`nested_in_same_class`).
A box is an OUTER BOUT if it is not itself nested and contains at least one flagged box of the same class in the
same recording. Call level = every box except outer bouts. Nothing in the team export is modified.

Also writes per-split / per-taxon counts and whether each box has frequency bounds (`freq_annotated`).

Usage: python b38_call_level_set.py <export_dir> <out_dir>
"""
import json
import sys
from pathlib import Path

import pandas as pd


def main(export, out):
    out.mkdir(parents=True, exist_ok=True)
    t = export / "tables"
    b = pd.read_csv(t / "boxes.csv")
    s = pd.read_csv(t / "splits.csv")[["recording_id", "split"]]
    b = b.merge(s, on="recording_id", how="left")
    outer = set()
    for _, d in b.groupby(["recording_id", "class_key"]):
        inner = d[d.nested_in_same_class]
        if inner.empty:
            continue
        for x in d[~d.nested_in_same_class].itertuples():
            if ((inner.t0 >= x.t0 - 1e-6) & (inner.t1 <= x.t1 + 1e-6)).any():
                outer.add(x.box_id)
    b["is_outer_bout"] = b.box_id.isin(outer)
    b["duration_s"] = (b.t1 - b.t0).round(4)
    calls = b[~b.is_outer_bout].copy()
    calls.to_csv(out / "boxes_call_level.csv", index=False)
    b[b.is_outer_bout].to_csv(out / "boxes_outer_bouts_removed.csv", index=False)
    cnt = calls.pivot_table(index="split", columns="taxon_class", values="box_id", aggfunc="count", fill_value=0)
    frq = calls.groupby(["split", "taxon_class"]).freq_annotated.mean().round(3).unstack()
    dur = calls.groupby(["split", "taxon_class"]).duration_s.median().round(3).unstack()
    stats = {"n_boxes_in": int(len(b)), "n_outer_bouts_removed": int(len(outer)), "n_call_level": int(len(calls)),
             "counts": cnt.to_dict(), "share_with_freq_bounds": frq.to_dict(), "median_duration_s": dur.to_dict()}
    (out / "stats.json").write_text(json.dumps(stats, indent=2, default=float))
    print(f"boxes {len(b)}, outer bouts removed {len(outer)}, call-level {len(calls)}")
    print(cnt.to_string()); print("\nshare with frequency bounds\n", frq.to_string())
    print("\nmedian duration (s)\n", dur.to_string())


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
