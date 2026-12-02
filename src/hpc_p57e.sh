#!/bin/bash
#SBATCH --job-name=pam_p57e
#SBATCH --partition=rtx
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --output=results/plan57/slurm_p57e_%j.out
# Doc 57 amendment 4: fixed-grid crops (G1 1 s / hop 0.5 s, G2 2 s / hop 1 s) instead of a detector.
cd ~/pam_india; PY=env/bin/python; R=preprocessing; M=data/baselines/name_map/name_map.csv
CALLS=results/quick_checks/time_oracle/calls_no_freq.csv; T=results/team_baselines; LFD=results/learned_fusion
O=results/plan57; BN=results/birdnet/scores; N=16
[ -f $O/grid/G2_boxes.csv ] || $PY src/b83_grid.py make $R $O/grid > $O/grid_make.log 2>&1 || exit 1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
for g in G1 G2; do
  for s in $(seq 0 $((N-1))); do
    $PY src/b78_box_embed.py $R $M $CALLS $O/emb_$g --shard $s/$N --boxes_csv $O/grid/${g}_boxes.csv > $O/emb_${g}_$s.log 2>&1 &
  done
  wait
  for f in $O/emb_${g}_*.log; do grep -q DONE $f || { echo "shard not finished: $f"; exit 1; }; done
  echo "$g SCORED $(date)"
done
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
$PY src/b83_grid.py run $R $T $LFD $BN $O/emb_G1 $O/emb_G2 $O/emb_union $O/grid_res > $O/grid.log 2>&1
echo ALLDONE $(date)
