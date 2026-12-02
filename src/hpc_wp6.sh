#!/bin/bash
#SBATCH --job-name=pam_wp6
#SBATCH --partition=rtx
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=05:00:00
#SBATCH --output=results/plan48/slurm_wp6_%j.out
cd ~/pam_india
O=results/plan48/panns_mammals; mkdir -p $O; N=16
for s in $(seq 0 $((N-1))); do
  envpanns/bin/python src/b71_panns_mammals.py preprocessing $O score --shard $s/$N > $O/shard$s.log 2>&1 &
done
wait
export OMP_NUM_THREADS=8
env/bin/python src/b71_panns_mammals.py preprocessing $O eval results/team_baselines results/learned_fusion results/birdnet/scores
echo ALLDONE $(date)
