#!/bin/bash
#SBATCH --job-name=pam_p57c
#SBATCH --partition=rtx
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=results/plan57/slurm_p57c_%j.out
# Doc 57 amendment 2: novelty-based selection of UNION-F1 crops (label-free), then L3 if KEEP.
cd ~/pam_india; PY=env/bin/python; R=preprocessing
CALLS=results/quick_checks/time_oracle/calls_no_freq.csv; T=results/team_baselines; LFD=results/learned_fusion
O=results/plan57; BN=results/birdnet/scores; OUT=$O/novel
ARGS="$R $T $LFD $BN $O/emb_union results/plan52/union_f1/det_boxes.csv $CALLS $O/emb_human $OUT"
mkdir -p $OUT
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
for j in 0 1 2 3 4 5 6 7; do $PY src/b81_novel_select.py $ARGS fit --job $j/8 > ${OUT}_fit$j.log 2>&1 & done
wait
for f in ${OUT}_fit*.log; do grep -q "FIT DONE" $f || { echo "fit not finished: $f"; exit 1; }; done
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
$PY src/b81_novel_select.py $ARGS report > $OUT.log 2>&1 || exit 1
if grep -q "DECISION: KEEP" $OUT.log; then
  $PY src/b81_novel_select.py $ARGS l3 > ${OUT}_l3.log 2>&1
fi
echo ALLDONE $(date)
