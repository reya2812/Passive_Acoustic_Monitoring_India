#!/bin/bash
#SBATCH --job-name=pam_p57b
#SBATCH --partition=rtx
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=results/plan57/slurm_p57b_%j.out
# Doc 57 amendment 1: coverage checks A and B, CRNN then UNION-F1 (needs job 18234's outputs).
cd ~/pam_india; PY=env/bin/python; R=preprocessing
CALLS=results/quick_checks/time_oracle/calls_no_freq.csv; T=results/team_baselines; LFD=results/learned_fusion; O=results/plan57
run() {  # hdir ddir b77dir out
  [ -f $4/report.json ] && return 0
  export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
  for j in 0 1 2 3 4 5 6; do $PY src/b80_coverage_checks.py $R $T $LFD $1 $2 $CALLS $3 $4 fit --job $j/7 > $4_fit$j.log 2>&1 & done
  wait
  export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
  $PY src/b80_coverage_checks.py $R $T $LFD $1 $2 $CALLS $3 $4 report > $4.log 2>&1
}
mkdir -p $O/cov_crnn $O/cov_union
run results/plan48/boxes_human results/plan48/boxes_crnn $O/decomp_crnn $O/cov_crnn; echo "CRNN DONE $(date)"
[ -f $O/decomp_union/report.json ] && run $O/emb_human $O/emb_union $O/decomp_union $O/cov_union && echo "UNION DONE $(date)"
echo ALLDONE $(date)
