#!/bin/bash
#SBATCH --job-name=pam_wp13
#SBATCH --partition=rtx
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=results/plan48/slurm_wp13_%j.out
# Doc 48 WP3 (BirdNET checks) and WP1/WP2 (comparison table), CPU only.
cd ~/pam_india
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=env/bin/python; R=preprocessing; T=results/team_baselines; LFD=results/learned_fusion; BN=results/birdnet/scores; O=results/plan48
$PY src/b66_birdnet_checks.py $R $T $LFD results/step3/v2/scores $BN $O/wp3_yolo > $O/wp3_yolo.log 2>&1 &
$PY src/b66_birdnet_checks.py $R $T $LFD results/quick_checks/grid/scores $BN $O/wp3_grid > $O/wp3_grid.log 2>&1 &
$PY src/b66_birdnet_checks.py $R $T $LFD results/step3/sed/scores $BN $O/wp3_crnn > $O/wp3_crnn.log 2>&1 &
$PY src/b64_compare_table.py $R $T $LFD $BN $O/wp1 --calls human_timing=results/quick_checks/time_oracle/scores crnn=results/step3/sed/scores yolo=results/step3/v2/scores > $O/wp1.log 2>&1 &
wait
$PY - <<'PY'
import sys; sys.path[:0] = ["src", "preprocessing"]
from pathlib import Path; import b12_team_baselines as b12
W, _, _ = b12.load_windows(Path("preprocessing"))
for c in ["source", "contributor", "ds_idx"]:
    print(c, W.groupby("split")[c].value_counts().to_string(), sep="\n")
PY
echo ALLDONE $(date)
