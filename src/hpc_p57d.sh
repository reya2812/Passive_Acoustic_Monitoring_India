#!/bin/bash
#SBATCH --job-name=pam_p57d
#SBATCH --partition=rtx
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --output=results/plan57/slurm_p57d_%j.out
# Doc 57 amendment 3: human-call novelty ceiling.
cd ~/pam_india; PY=env/bin/python; R=preprocessing
CALLS=results/quick_checks/time_oracle/calls_no_freq.csv; T=results/team_baselines; LFD=results/learned_fusion; O=results/plan57
ARGS="$R $T $LFD $O/emb_human $O/emb_union $CALLS $O/decomp_union $O/ceiling"
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
$PY src/b82_novel_ceiling.py $ARGS fit > $O/ceiling_fit.log 2>&1 || exit 1
$PY src/b82_novel_ceiling.py $ARGS report > $O/ceiling.log 2>&1
echo ALLDONE $(date)
