#!/bin/bash
#SBATCH --job-name=pam_p54_l3pn
#SBATCH --partition=rtx
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --output=results/plan54/slurm_l3pn_%j.out
# Doc 54 addition: PANNs mammal expert on the final two-branch model (L3, robust CRNN).
cd ~/pam_india; export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
env/bin/python src/b76_l3_panns.py preprocessing results/team_baselines results/learned_fusion \
  results/birdnet/scores results/plan52/crnn_robust/scores results/plan48/panns_mammals results/plan54/l3_panns
echo ALLDONE $(date)
