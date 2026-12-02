"""Baselines, step 1: cut every recording into 5 s windows and label them.

Windows: non-overlapping 5 s (Perch input), starting at 0; the last window of a
recording is zero-padded. Every window is kept, including empty ones
(evaluation needs them).

Labels (window x class), from boxes.csv. A box of class c makes window w
  positive   if overlap(box, w) >= min(MIN_OVERLAP_S, MIN_OVERLAP_FRAC * box length)
  ambiguous  if it overlaps w, but less than that (a call clipped at the edge).
Ambiguous pairs are neither positive nor negative for that class; metrics
skip them. Any other (window, class) pair counts as negative, with the caveat
that Type A labels are not exhaustive (unboxed calls exist).

Outputs (out_dir):
  windows.csv       window_id, recording_id, split, t0, t1, n_classes_pos, subset
  window_labels.csv window_id, class_key, status (pos/amb), overlap_s, n_boxes
  subset: empty (no positive class) / single (1 class) / overlap (>=2 classes)

Usage: python b01_windows.py <tables_dir> <out_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

WIN_S = 5.0
MIN_OVERLAP_S = 1.0
MIN_OVERLAP_FRAC = 0.5


def main(tables: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rec = pd.read_csv(tables / "recordings.csv")
    box = pd.read_csv(tables / "boxes.csv")

    rows = []
    for r in rec.itertuples():
        n = max(1, int(np.ceil(r.duration_s / WIN_S - 1e-9)))
        for i in range(n):
            rows.append((f"{r.recording_id}__{i:05d}", r.recording_id, r.split,
                         i * WIN_S, (i + 1) * WIN_S, i))
    win = pd.DataFrame(rows, columns=["window_id", "recording_id", "split", "t0", "t1", "win_idx"])

    # Box -> every window it touches.
    box = box[box["class_key"].notna()].copy()
    box["class_key"] = box["class_key"].astype("int64")
    box["i0"] = np.floor(box["t0"] / WIN_S).astype(int)
    box["i1"] = np.floor((box["t1"] - 1e-9) / WIN_S).astype(int)
    box["n"] = box["i1"] - box["i0"] + 1
    bx = box.loc[box.index.repeat(box["n"])].copy()
    bx["win_idx"] = bx["i0"] + bx.groupby(level=0).cumcount()
    w0 = bx["win_idx"] * WIN_S
    bx["overlap_s"] = (np.minimum(bx["t1"], w0 + WIN_S) - np.maximum(bx["t0"], w0)).clip(lower=0)
    need = np.minimum(MIN_OVERLAP_S, MIN_OVERLAP_FRAC * (bx["t1"] - bx["t0"]))
    bx["is_pos"] = bx["overlap_s"] >= need - 1e-9
    bx = bx[bx["overlap_s"] > 0]
    bx["window_id"] = bx["recording_id"] + "__" + bx["win_idx"].map("{:05d}".format)

    lab = (bx.groupby(["window_id", "class_key"])
             .agg(any_pos=("is_pos", "any"), overlap_s=("overlap_s", "max"), n_boxes=("box_id", "size"))
             .reset_index())
    lab["status"] = np.where(lab["any_pos"], "pos", "amb")
    lab = lab.drop(columns="any_pos")
    missing = set(lab["window_id"]) - set(win["window_id"])
    assert not missing, f"{len(missing)} labelled windows outside recordings, e.g. {sorted(missing)[:3]}"

    npos = lab[lab["status"] == "pos"].groupby("window_id").size()
    win["n_classes_pos"] = win["window_id"].map(npos).fillna(0).astype(int)
    win["subset"] = np.select([win["n_classes_pos"] == 0, win["n_classes_pos"] == 1],
                              ["empty", "single"], "overlap")
    win.to_csv(out / "windows.csv", index=False)
    lab.to_csv(out / "window_labels.csv", index=False)

    summary = {
        "rule": f"pos if overlap >= min({MIN_OVERLAP_S} s, {MIN_OVERLAP_FRAC} x box length); "
                "smaller overlap = ambiguous (ignored)",
        "windows": int(len(win)),
        "windows_by_split": win["split"].value_counts().to_dict(),
        "subset_by_split": {k: v.to_dict() for k, v in win.groupby("split")["subset"].value_counts().unstack(fill_value=0).iterrows()},
        "label_pairs": lab["status"].value_counts().to_dict(),
        "boxes_used": int(len(box)),
    }
    (out / "windows_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
