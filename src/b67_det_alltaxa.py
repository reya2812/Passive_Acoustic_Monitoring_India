"""Doc 48 WP4: all-call-types labels for the detector v2 images (RT-DETR / DETR), images shared by symlink.

Labels: call-level boxes of every taxon (window_boxes.csv ∩ boxes_call_level.csv); boxes without frequency bounds get
the full band (0-16 kHz) since the call branch only uses timing (doc 41). Same clipping / drops as b49.
Folders mirror data/detector_v2: det_train, train_fit, val_all, test, test_region; det_val = val windows with >= 1 call.
Writes data.yaml (det_train) and data_full.yaml (+ train_fit windows with >= 1 call), windows.csv, boxes_eval.csv, meta.json.
Usage: python b67_det_alltaxa.py <repo> <call_level.csv> <v2_dir> <out_dir>
"""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from b49_det_dataset import yolo_lines

repo, calls, v2, out = Path(sys.argv[1]).resolve(), sys.argv[2], Path(sys.argv[3]).resolve(), Path(sys.argv[4]).resolve()
B = pd.read_csv(repo / "data/processed/window_boxes.csv")
B = B.merge(pd.read_csv(calls, usecols=["box_id", "freq_annotated"]), on="box_id")
nof = B.f0.isna() | B.f1.isna() | ~B.freq_annotated.astype(bool)
B.loc[nof, "f0"] = 0.0; B.loc[nof, "f1"] = 16000.0
bb = {w: g for w, g in B.groupby("window_id")}
Wn = pd.read_csv(v2 / "windows.csv")
Wn["has"] = Wn.window_id.isin(bb)
for f in ["det_train", "train_fit", "val_all", "test", "test_region", "det_val"]:
    (out / f / "labels").mkdir(parents=True, exist_ok=True)
    if not (out / f / "images").exists():
        os.symlink(v2 / ("val_all" if f == "det_val" else f) / "images", out / f / "images") if f != "det_val" else (out / f / "images").mkdir()
n = 0
for r in Wn.itertuples():
    lab = yolo_lines(bb[r.window_id]) if r.window_id in bb else []
    (out / r.folder / "labels" / f"{r.window_id}.txt").write_text("\n".join(lab) + ("\n" if lab else "")); n += 1
for w in Wn[(Wn.folder == "val_all") & Wn.has].window_id:
    for sub, ext, src in (("images", ".png", v2 / "val_all/images"), ("labels", ".txt", out / "val_all/labels")):
        d = out / "det_val" / sub / f"{w}{ext}"
        if not d.exists():
            d.symlink_to(src / f"{w}{ext}")
lst = out / "train_fit_with_calls.txt"
lst.write_text("\n".join(str(out / "train_fit/images" / f"{w}.png") for w in Wn[(Wn.folder == "train_fit") & Wn.has].window_id) + "\n")
(out / "data.yaml").write_text(f"path: {out}\ntrain: det_train/images\nval: det_val/images\nnames:\n  0: call\n")
(out / "data_full.yaml").write_text(f"path: {out}\ntrain: [det_train/images, {lst.name}]\nval: det_val/images\nnames:\n  0: call\n")
Wn.to_csv(out / "windows.csv", index=False)
W = pd.read_csv(v2 / "boxes_eval.csv", nrows=1).columns
pd.read_csv(v2 / "boxes_eval.csv").to_csv(out / "boxes_eval.csv", index=False)     # gate measure stays bird boxes (b51)
(out / "meta.json").write_text((v2 / "meta.json").read_text())
print(f"labels for {n} windows; det_val {int(((Wn.folder == 'val_all') & Wn.has).sum())}; "
      f"train_fit with calls {int(((Wn.folder == 'train_fit') & Wn.has).sum())}; boxes {len(B)} ({int(nof.sum())} without freq)")
