"""Check that a b46 scores dir covers every window that has a box (window_subset windows only).
Usage: python b61_audit_scores.py <repo> <call_level.csv> <scores_dir> <kind> [boxes_csv]
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
repo = Path(sys.argv[1]).resolve(); sys.path.insert(0, str(repo))
import b12_team_baselines as b12
from b41_split_scores import window_subset
W, _, _ = b12.load_windows(repo); S = window_subset(W)
if len(sys.argv) > 5:
    B = pd.read_csv(sys.argv[5], usecols=["window_id"])
else:
    B = pd.read_csv(repo / "data/processed/window_boxes.csv", usecols=["window_id", "box_id"])
    B = B.merge(pd.read_csv(sys.argv[2], usecols=["box_id"]), on="box_id")
exp = set(B.window_id) & set(S.window_id)
got = set()
for f in Path(sys.argv[3]).glob(f"{sys.argv[4]}_shard*_part*.npz"):
    got.update(np.load(f)["ids"].tolist())
miss = exp - got
sp = S.set_index("window_id").split
print(f"{sys.argv[3]} {sys.argv[4]}: expected {len(exp)}, scored {len(got & exp)}, missing {len(miss)}",
      pd.Series([sp[w] for w in miss]).value_counts().to_dict() if miss else "")
sys.exit(1 if miss else 0)
