"""Doc 36: detector boxes for step 3 -> one CSV (window_id, box_id, t0, t1, f_low, f_high) for b46 --boxes_csv.
train_fit windows take boxes from the detector that never saw them (fit_eval_dir); val / test / test_region take
boxes from the chosen detector (main_eval_dir). Each uses its own val-picked confidence threshold; top-k per window.
Usage: python b53_make_det_boxes.py <fit_eval_dir> <main_eval_dir> <out.csv> [--topk 10]
"""
import argparse, json
from pathlib import Path
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("fit_eval"); ap.add_argument("main_eval"); ap.add_argument("out"); ap.add_argument("--topk", type=int, default=10)
a = ap.parse_args()
parts = []
for d, folders in [(Path(a.fit_eval), ["train_fit"]), (Path(a.main_eval), ["val_all", "test", "test_region"])]:
    conf = json.load(open(d / "metrics.json"))["conf"]
    P = pd.read_csv(d / "pred_boxes.csv")
    P = P[P.folder.isin(folders) & (P.conf >= conf)]
    P = P.sort_values("conf", ascending=False).groupby("window_id").head(a.topk)
    print(f"{d.name}: conf {conf}, {len(P)} boxes in {P.window_id.nunique()} windows ({', '.join(folders)})")
    parts.append(P)
P = pd.concat(parts)
P = P.assign(t0=P.t0.clip(0, 5), t1=P.t1.clip(0, 5), f_low=P.f0.clip(0, 16000), f_high=P.f1.clip(0, 16000))
P = P[(P.t1 > P.t0) & (P.f_high > P.f_low)].reset_index(drop=True)
P["box_id"] = [f"d{i:07d}" for i in range(len(P))]
P[["window_id", "box_id", "t0", "t1", "f_low", "f_high", "conf", "folder"]].to_csv(a.out, index=False)
print(f"wrote {len(P)} boxes")
