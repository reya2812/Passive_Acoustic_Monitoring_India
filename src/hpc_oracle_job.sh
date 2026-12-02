#!/bin/bash
#SBATCH --job-name=pam_oracle
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=results/oracle_boxes/slurm_%j.out
# Doc 31 step 1 on the Plaksha HPC: per-box Perch scores (SIL, V5) then the oracle evaluation (b47).
cd ~/pam_india
PY=env/bin/python; R=preprocessing; M=data/baselines/name_map/name_map.csv
C=data/derived/call_level/boxes_call_level.csv; O=results/oracle_boxes/scores; N=16
nvidia-smi -L
for K in SIL V5; do
  for s in $(seq 0 $((N-1))); do
    $PY src/b46_box_scores.py $R $M $C $O $K --shard $s/$N --threads 2 --gpu > results/oracle_boxes/${K}_hpc_shard$s.log 2>&1 &
  done
  wait
  echo "$K finished $(date)"
done
$PY src/b47_oracle_eval.py $R results/team_baselines results/learned_fusion $O results/oracle_boxes/eval
echo ALLDONE $(date)
