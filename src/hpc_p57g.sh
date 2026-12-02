#!/bin/bash
#SBATCH --job-name=pam_p57g
#SBATCH --partition=rtx
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=results/plan57/slurm_p57g_%j.out
# Doc 57 amendment 5: fits + report for Bird MixIT (after jobs p57e and p57f).
cd ~/pam_india; PY=env/bin/python; R=preprocessing; T=results/team_baselines; LFD=results/learned_fusion
O=results/plan57; BN=results/birdnet/scores
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
$PY src/b85_mixit_fit.py $R $T $LFD $BN $O/mix4 $O/mix8 $O/emb_union $O/grid_res $O/mix_res > $O/mix.log 2>&1
echo ALLDONE $(date)
