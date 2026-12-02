#!/bin/bash
#SBATCH --job-name=pam_birdnet
#SBATCH --partition=rtx
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=results/birdnet/slurm_%j.out
# Doc 36 bird-specialist branch: BirdNET scores on every window (CPU only).
cd ~/pam_india
MD=envbn/lib/python3.12/site-packages/birdnetlib/models/analyzer; N=32
for s in $(seq 0 $((N-1))); do
  envbn/bin/python src/b54_birdnet_scores.py preprocessing $MD results/birdnet/scores --shard $s/$N > results/birdnet/shard$s.log 2>&1 &
done
wait
ls results/birdnet/scores | wc -l
echo ALLDONE $(date)
