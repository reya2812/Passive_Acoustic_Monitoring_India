#!/bin/bash
#SBATCH --job-name=pam_p57i
#SBATCH --partition=rtx
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=results/plan57/slurm_p57i_%j.out
# Doc 57 amendment 7: multi-scale grid + trained head on grid crops.
cd ~/pam_india; PY=env/bin/python; R=preprocessing; O=results/plan57
CALLS=results/quick_checks/time_oracle/calls_no_freq.csv
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
$PY src/b88_grid_improve.py $R results/team_baselines results/learned_fusion results/birdnet/scores $O/emb_G1 $O/emb_G2 $O/emb_human $CALLS $O/improve > $O/improve.log 2>&1
echo ALLDONE $(date)
