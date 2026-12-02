#!/bin/bash
#SBATCH --job-name=pam_step3t
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=results/step3/slurm_%j.out
# Doc 36: full architecture with automatic detector boxes. Args: <fit_eval_dir> <main_eval_dir> <tag>
cd ~/pam_india
FIT=$1; MAIN=$2; TAG=$3
O=results/step3/$TAG; mkdir -p $O/scores
PY=env/bin/python; R=preprocessing; M=data/baselines/name_map/name_map.csv; C=data/derived/call_level/boxes_call_level.csv
nvidia-smi -L
$PY src/b53_make_det_boxes.py $FIT $MAIN $O/det_boxes.csv --topk 10 || exit 1
$PY -c "import pandas as pd; B=pd.read_csv('$O/det_boxes.csv'); B.assign(f_low=0.0, f_high=16000.0).to_csv('$O/det_boxes.csv', index=False); print('timing only:', len(B))"
N=16
for s in $(seq 0 $((N-1))); do
  $PY src/b46_box_scores.py $R $M $C $O/scores V5 --shard $s/$N --threads 2 --gpu --boxes_csv $O/det_boxes.csv > $O/V5_shard$s.log 2>&1 &
done
wait
for r in 1 2; do $PY src/b61_audit_scores.py $R $C $O/scores V5 $O/det_boxes.csv && break; for s in $(seq 0 $((N-1))); do $PY src/b46_box_scores.py $R $M $C $O/scores V5 --shard $s/$N --threads 2 --gpu --boxes_csv $O/det_boxes.csv >> $O/V5_shard$s.log 2>&1 & done; wait; done
$PY src/b61_audit_scores.py $R $C $O/scores V5 $O/det_boxes.csv || exit 1
echo "scores done $(date)"
$PY src/b47_oracle_eval.py $R results/team_baselines results/learned_fusion $O/scores $O/eval
$PY src/b48_oracle_diagnostics.py $R results/team_baselines results/learned_fusion $O/scores $O/eval
echo ALLDONE $(date)
