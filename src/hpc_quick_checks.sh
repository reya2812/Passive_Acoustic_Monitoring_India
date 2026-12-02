#!/bin/bash
#SBATCH --job-name=pam_quick
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=results/quick_checks/slurm_%j.out
# Doc 40: check A (human boxes, no band-pass) and check B (detector-free 27-tile grid).
cd ~/pam_india
PY=env/bin/python; R=preprocessing; M=data/baselines/name_map/name_map.csv
C=data/derived/call_level/boxes_call_level.csv; Q=results/quick_checks; N=16
mkdir -p $Q/time_oracle/scores $Q/grid/scores
nvidia-smi -L
# A: same call-level boxes with freq_annotated = False -> b46 skips the band-pass
$PY -c "import pandas as pd; C=pd.read_csv('$C'); C.assign(freq_annotated=False).to_csv('$Q/time_oracle/calls_no_freq.csv', index=False); print('A boxes', len(C))"
for s in $(seq 0 $((N-1))); do
  $PY src/b46_box_scores.py $R $M $Q/time_oracle/calls_no_freq.csv $Q/time_oracle/scores V5 --shard $s/$N --threads 2 --gpu > $Q/time_oracle/V5_shard$s.log 2>&1 &
done
wait; echo "A scores done $(date)"
$PY src/b47_oracle_eval.py $R results/team_baselines results/learned_fusion $Q/time_oracle/scores $Q/time_oracle/eval
# B: grid
$PY src/b57_grid_boxes.py $R $Q/grid/grid_boxes.csv || exit 1
for s in $(seq 0 $((N-1))); do
  $PY src/b46_box_scores.py $R $M $C $Q/grid/scores V5 --shard $s/$N --threads 2 --gpu --boxes_csv $Q/grid/grid_boxes.csv > $Q/grid/V5_shard$s.log 2>&1 &
done
wait; echo "B scores done $(date)"
$PY src/b47_oracle_eval.py $R results/team_baselines results/learned_fusion $Q/grid/scores $Q/grid/eval
# reported only: grid + BirdNET
mkdir -p $Q/grid/scores_bn
ln -sf $PWD/$Q/grid/scores/V5_shard* $Q/grid/scores_bn/; ln -sf $PWD/results/birdnet/scores/BN_shard* $Q/grid/scores_bn/
$PY src/b47_oracle_eval.py $R results/team_baselines results/learned_fusion $Q/grid/scores_bn $Q/grid/eval_bn
$PY src/b56_compare_systems.py $R results/step3/v2/eval_bn/scores_BOTH.npz $Q/grid/eval_bn/scores_BOTH.npz
echo ALLDONE $(date)
