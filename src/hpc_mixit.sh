#!/bin/bash
#SBATCH --job-name=pam_mixit
#SBATCH --partition=rtx
#SBATCH --cpus-per-task=64
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=results/mixit_branch/slurm_%j.out
# Doc 44 test 2 (CPU only): MixIT + noise filter + Perch per channel, then the b47 fit for MXF and MX.
cd ~/pam_india
R=preprocessing; M=data/baselines/name_map/name_map.csv; O=results/mixit_branch; N=32
export TF_CPP_MIN_LOG_LEVEL=2
for r in 1 2; do
  for s in $(seq 0 $((N-1))); do
    envtf/bin/python src/b63_mixit_branch.py $R $M models/bird_mixit/output_sources8 $O/scores --shard $s/$N --threads 2 >> $O/shard$s.log 2>&1 &
  done
  wait
done
env/bin/python - <<'PY' || exit 1
import sys; sys.path[:0] = ["src", "preprocessing"]
from pathlib import Path; import numpy as np
import b12_team_baselines as b12; from b41_split_scores import window_subset
W, _, _ = b12.load_windows(Path("preprocessing")); exp = set(window_subset(W).window_id)
for k in ["MX", "MXF"]:
    got = set()
    for f in Path("results/mixit_branch/scores").glob(f"{k}_shard*_part*.npz"):
        got.update(np.load(f)["ids"].tolist())
    print(k, "expected", len(exp), "scored", len(got & exp)); assert exp <= got, f"{k} incomplete"
cls = np.concatenate([np.load(f)["cls"] for f in Path("results/mixit_branch/scores").glob("MXF_shard*_part*.npz")])
print("channel classes (active, silent, broadband, tonal):", np.bincount(cls.ravel(), minlength=4) / cls.size,
      "windows with no active channel:", float((cls != 0).all(1).mean()))
PY
mkdir -p $O/dir_MXF $O/dir_MX
ln -sf $PWD/$O/scores/MXF_shard* $O/dir_MXF/; ln -sf $PWD/$O/scores/MX_shard* $O/dir_MX/
env/bin/python src/b47_oracle_eval.py $R results/team_baselines results/learned_fusion $O/dir_MXF $O/eval_MXF
env/bin/python src/b47_oracle_eval.py $R results/team_baselines results/learned_fusion $O/dir_MX $O/eval_MX
echo ALLDONE $(date)
