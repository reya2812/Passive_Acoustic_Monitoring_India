#!/bin/bash
#SBATCH --job-name=pam_ytime
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=results/time_detector/slurm_yolo_time_%j.out
# Doc 42 stage 1: doc 38's YOLO boxes (v2a on train_fit, v2b elsewhere) with frequency limits dropped.
cd ~/pam_india
PY=env/bin/python; R=preprocessing; M=data/baselines/name_map/name_map.csv
C=data/derived/call_level/boxes_call_level.csv; O=results/time_detector/yolo_time; N=16
mkdir -p $O/scores
$PY -c "import pandas as pd; B=pd.read_csv('results/step3/v2/det_boxes.csv'); B.assign(f_low=0.0, f_high=16000.0).to_csv('$O/time_boxes.csv', index=False); print('boxes', len(B))"
for s in $(seq 0 $((N-1))); do
  $PY src/b46_box_scores.py $R $M $C $O/scores V5 --shard $s/$N --threads 2 --gpu --boxes_csv $O/time_boxes.csv > $O/V5_shard$s.log 2>&1 &
done
wait; echo "scores done $(date)"
$PY src/b47_oracle_eval.py $R results/team_baselines results/learned_fusion $O/scores $O/eval
echo ALLDONE $(date)
