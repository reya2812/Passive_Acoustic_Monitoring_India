#!/bin/bash
#SBATCH --job-name=pam_penalty
#SBATCH --partition=rtx
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=results/overlap_penalty/slurm_%j.out
# Doc 44 test 1 (CPU only).
cd ~/pam_india
O=results/overlap_penalty; R=preprocessing; N=16
for s in $(seq 0 $((N-1))); do
  env/bin/python src/b62_overlap_penalty.py $R $O score perch --shard $s/$N > $O/perch_$s.log 2>&1 &
  envbn/bin/python src/b62_overlap_penalty.py $R $O score birdnet --shard $s/$N > $O/birdnet_$s.log 2>&1 &
done
wait
env/bin/python src/b62_overlap_penalty.py $R $O analyze
echo ALLDONE $(date)
