#!/bin/bash
#SBATCH --job-name=pam_p57h
#SBATCH --partition=rtx
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --output=results/plan57/slurm_p57h_%j.out
# Doc 57 amendment 6: G1 grid through the V5 pipeline (same as hpc_fullsys_cpu.sh), then b86 fits.
cd ~/pam_india; PY=env/bin/python; R=preprocessing; M=data/baselines/name_map/name_map.csv; C=data/derived/call_level/boxes_call_level.csv
T=results/team_baselines; LFD=results/learned_fusion; BN=results/birdnet/scores
O=results/plan57/g1_v5; mkdir -p $O/scores; N=16; BX=results/plan57/grid/G1_boxes.csv
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
for r in 0 1 2; do
  $PY src/b61_audit_scores.py $R $C $O/scores V5 $BX > /dev/null 2>&1 && break
  for s in $(seq 0 $((N-1))); do
    $PY src/b46_box_scores.py $R $M $C $O/scores V5 --shard $s/$N --threads 2 --boxes_csv $BX >> $O/V5_shard$s.log 2>&1 &
  done
  wait
done
$PY src/b61_audit_scores.py $R $C $O/scores V5 $BX || exit 1
echo "scores done $(date)"
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
$PY src/b86_grid_v5.py $R $T $LFD $BN results/plan52/union_f1/scores $O/scores $O/res > results/plan57/g1_v5.log 2>&1
echo ALLDONE $(date)
