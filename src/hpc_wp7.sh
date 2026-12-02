#!/bin/bash
#SBATCH --job-name=pam_wp7
#SBATCH --partition=rtx
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=10:00:00
#SBATCH --output=results/plan48/slurm_wp7_%j.out
# Doc 48 WP7 + L2: per-box Perch scores (CPU) for human timing and CRNN boxes, then degraded-oracle fits and slot fits.
cd ~/pam_india
PY=env/bin/python; R=preprocessing; M=data/baselines/name_map/name_map.csv; C=data/derived/call_level/boxes_call_level.csv
O=results/plan48; N=16
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
for s in $(seq 0 $((N-1))); do
  $PY src/b46_box_scores.py $R $M results/quick_checks/time_oracle/calls_no_freq.csv $O/boxes_human V5 --shard $s/$N --threads 2 --save_boxes > $O/boxes_human_$s.log 2>&1 &
done
wait
$PY src/b61_audit_scores.py $R $C $O/boxes_human V5 || exit 1
for s in $(seq 0 $((N-1))); do
  $PY src/b46_box_scores.py $R $M $C $O/boxes_crnn V5 --shard $s/$N --threads 2 --save_boxes --boxes_csv results/step3/sed/det_boxes.csv > $O/boxes_crnn_$s.log 2>&1 &
done
wait
$PY src/b61_audit_scores.py $R $C $O/boxes_crnn V5 results/step3/sed/det_boxes.csv || exit 1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
T=results/team_baselines; LFD=results/learned_fusion
$PY src/b70_degraded_oracle.py $R $T $LFD $O/boxes_human $O/boxes_crnn $O/wp7 l2 > $O/l2.log 2>&1 &
for j in 0 1 2 3 4 5; do
  $PY src/b70_degraded_oracle.py $R $T $LFD $O/boxes_human $O/boxes_crnn $O/wp7 wp7 --job $j/6 > $O/wp7_$j.log 2>&1 &
done
wait
echo ALLDONE $(date)
