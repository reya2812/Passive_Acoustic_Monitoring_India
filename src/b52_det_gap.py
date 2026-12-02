"""Doc 33 diagnostic (reported, not part of the gate): why is test box recall far below val?
Recall@0.3 at the val-picked conf, by split x box duration, by split x state, and per recording spread.
Usage: python b52_det_gap.py <dataset_dir> <eval_dir>
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from b51_det_eval import iou

ds, ev = Path(sys.argv[1]), Path(sys.argv[2])
conf = json.load(open(ev / "metrics.json"))["conf"]
P = pd.read_csv(ev / "pred_boxes.csv"); P = P[(P.conf >= conf) & (P.folder != "det_val")]
B = pd.read_csv(ds / "boxes_eval.csv"); B = B[(B.taxon_class == "Aves") & B.split.isin(["val", "test", "test_region", "train"])]
B = B.assign(t0=B.t0.clip(0, 5), t1=B.t1.clip(0, 5))
pg = {w: g[["t0", "t1", "f0", "f1"]].to_numpy(float) for w, g in P.groupby("window_id")}
hit = np.zeros(len(B), bool)
for i, r in enumerate(B[["window_id", "t0", "t1", "f0", "f1"]].itertuples(index=False)):
    p = pg.get(r.window_id)
    if p is not None:
        hit[i] = (iou(np.array([[r.t0, r.t1, r.f0, r.f1]]), p) >= 0.3).any()
B = B.assign(hit=hit, dur=(B.t1 - B.t0), state=B.file.str.split("_").str[1],
             band=(B.f1 - B.f0), fmid=(B.f0 + B.f1) / 2)
B["dur_bin"] = pd.cut(B.dur, [0, 0.1, 0.3, 1, 2, 5.01])
B["fmid_bin"] = pd.cut(B.fmid, [0, 2000, 4000, 8000, 16001])
seen = B.query("split == 'train'")
B = B[B.split != "train"]
pd.set_option("display.width", 200)
print("recall by split x duration\n", B.pivot_table(index="dur_bin", columns="split", values="hit", aggfunc=["mean", "size"], observed=True).round(2))
print("recall by split x centre freq\n", B.pivot_table(index="fmid_bin", columns="split", values="hit", aggfunc=["mean", "size"], observed=True).round(2))
print("recall by state\n", B.groupby(["split", "state"]).hit.agg(["mean", "size"]).round(2).query("size >= 30").to_string())
sp = set(seen.species_key)
B["species_in_det_train"] = B.species_key.isin(set(seen[~seen.fit].species_key)) if "fit" in seen else B.species_key.isin(sp)
print("recall by species seen in detector-train half\n", B.groupby(["split", "species_in_det_train"]).hit.agg(["mean", "size"]).round(2).to_string())
r = B.groupby(["split", "file"]).hit.mean()
print("per-recording recall quartiles\n", r.groupby(level=0).describe()[["count", "25%", "50%", "75%"]].round(2))
