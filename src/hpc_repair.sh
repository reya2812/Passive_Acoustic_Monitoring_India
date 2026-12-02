#!/bin/bash
#SBATCH --job-name=pam_repair
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=results/repair_slurm_%j.out
# Fill the windows lost to GPU out-of-memory crashes (b46 resumes), verify coverage, then refit.
cd ~/pam_india
PY=env/bin/python; R=preprocessing; M=data/baselines/name_map/name_map.csv
C=data/derived/call_level/boxes_call_level.csv; N=8
nvidia-smi -L
fill() {  # <scores_dir> <kind> <logdir> [boxes_csv]
  for r in 1 2 3; do
    for s in $(seq 0 $((N-1))); do
      $PY src/b46_box_scores.py $R $M $C $1 $2 --shard $s/$N --threads 2 --gpu ${4:+--boxes_csv $4} > $3/repair_$2_r${r}_s$s.log 2>&1 &
    done
    wait
    $PY src/b61_audit_scores.py $R $C $1 $2 $4 && return 0
  done
  return 1
}
fill results/oracle_boxes/scores V5 results/oracle_boxes || exit 1
fill results/oracle_boxes/scores SIL results/oracle_boxes || exit 1
$PY src/b47_oracle_eval.py $R results/team_baselines results/learned_fusion results/oracle_boxes/scores results/oracle_boxes/eval_fixed
Q=results/quick_checks/grid
fill $Q/scores V5 $Q $Q/grid_boxes.csv || exit 1
$PY src/b47_oracle_eval.py $R results/team_baselines results/learned_fusion $Q/scores $Q/eval_fixed
ln -sf $PWD/$Q/scores/V5_shard* $Q/scores_bn/
$PY src/b47_oracle_eval.py $R results/team_baselines results/learned_fusion $Q/scores_bn $Q/eval_bn_fixed
$PY src/b56_compare_systems.py $R results/step3/v2/eval_bn/scores_BOTH.npz $Q/eval_bn_fixed/scores_BOTH.npz
O=results/time_detector/yolo_time
fill $O/scores V5 $O $O/time_boxes.csv || exit 1
$PY src/b47_oracle_eval.py $R results/team_baselines results/learned_fusion $O/scores $O/eval_fixed
echo ALLDONE $(date)
