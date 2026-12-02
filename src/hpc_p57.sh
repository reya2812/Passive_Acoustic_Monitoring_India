#!/bin/bash
#SBATCH --job-name=pam_p57
#SBATCH --partition=rtx
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=10:00:00
#SBATCH --requeue
#SBATCH --output=results/plan57/slurm_p57_%j.out
# Doc 57: tests 1-2 (gain decomposition) on CRNN boxes, embeddings for human + UNION-F1 boxes, tests 1-2 on UNION-F1, test 3.
cd ~/pam_india; mkdir -p results/plan57
PY=env/bin/python; R=preprocessing; M=data/baselines/name_map/name_map.csv
CALLS=results/quick_checks/time_oracle/calls_no_freq.csv; T=results/team_baselines; LFD=results/learned_fusion
O=results/plan57; BN=results/birdnet/scores; N=16
# step 1: tests 1-2 on the original CRNN boxes (existing per-box scores)
if [ ! -f $O/decomp_crnn/report.json ]; then
  export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
  for j in $(seq 0 7); do
    $PY src/b77_gain_decomp.py $R $T $LFD results/plan48/boxes_human results/plan48/boxes_crnn $CALLS $O/decomp_crnn fit --job $j/8 > $O/decomp_crnn_fit$j.log 2>&1 &
  done
  wait
  export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
  $PY src/b77_gain_decomp.py $R $T $LFD results/plan48/boxes_human results/plan48/boxes_crnn $CALLS $O/decomp_crnn report > $O/decomp_crnn.log 2>&1 || exit 1
  echo "STEP1 DONE $(date)"
fi
# step 2: embeddings + logits for human boxes and UNION-F1 intervals
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
for s in $(seq 0 $((N-1))); do
  $PY src/b78_box_embed.py $R $M $CALLS $O/emb_human --shard $s/$N > $O/emb_human_$s.log 2>&1 &
done
wait
for s in $(seq 0 $((N-1))); do
  $PY src/b78_box_embed.py $R $M $CALLS $O/emb_union --shard $s/$N --boxes_csv results/plan52/union_f1/det_boxes.csv > $O/emb_union_$s.log 2>&1 &
done
wait
for f in $O/emb_*_*.log; do grep -q DONE $f || { echo "embedding shard not finished: $f"; exit 1; }; done
echo "STEP2 DONE $(date)"
# step 3: tests 1-2 on UNION-F1 boxes (the final model's detector)
if [ ! -f $O/decomp_union/report.json ]; then
  for j in $(seq 0 7); do
    $PY src/b77_gain_decomp.py $R $T $LFD $O/emb_human $O/emb_union $CALLS $O/decomp_union fit --job $j/8 > $O/decomp_union_fit$j.log 2>&1 &
  done
  wait
  export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
  $PY src/b77_gain_decomp.py $R $T $LFD $O/emb_human $O/emb_union $CALLS $O/decomp_union report > $O/decomp_union.log 2>&1
  echo "STEP3 DONE $(date)"
fi
# step 4: test 3, the trained call head
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
$PY src/b79_call_head.py $R $T $LFD $BN $O/emb_human $O/emb_union $CALLS $O/call_head > $O/call_head.log 2>&1
echo "ALLDONE $(date)"
