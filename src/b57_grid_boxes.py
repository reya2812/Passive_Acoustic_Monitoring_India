"""Doc 40 check B: detector-free grid boxes for b46 --boxes_csv.
9 time slots (1 s, every 0.5 s) x 3 bands (0-3k, 3-7k, 7-16k Hz) = 27 tiles per window, for every window b46 scores
(val / test / test_region + b41.window_subset half of train).
Usage: python b57_grid_boxes.py <repo> <out.csv>
"""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
repo = Path(sys.argv[1]).resolve(); sys.path.insert(0, str(repo))
import b12_team_baselines as b12
from b41_split_scores import window_subset

W, _, _ = b12.load_windows(repo)
S = window_subset(W)
T = [(t, t + 1.0) for t in [i * 0.5 for i in range(9)]]
F = [(0.0, 3000.0), (3000.0, 7000.0), (7000.0, 16000.0)]
tiles = [(i, t0, t1, f0, f1) for i, ((t0, t1), (f0, f1)) in enumerate((t, f) for t in T for f in F)]
rows = [(w, f"g{n:07d}_{i:02d}", t0, t1, f0, f1) for n, w in enumerate(S.window_id) for i, t0, t1, f0, f1 in tiles]
G = pd.DataFrame(rows, columns=["window_id", "box_id", "t0", "t1", "f_low", "f_high"])
G.to_csv(sys.argv[2], index=False)
print(f"grid: {len(S)} windows x {len(tiles)} tiles = {len(G)} boxes")
