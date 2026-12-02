#!/bin/bash
#SBATCH --job-name=pam_panns
#SBATCH --partition=rtx
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=results/plan48/slurm_panns_%j.out
# Doc 48 WP5: PANNs CNN14 zero-shot frame scores (CPU) -> intervals (b60, low theta grid) -> gate.
cd ~/pam_india
O=results/plan48/panns; mkdir -p $O; N=16
for s in $(seq 0 $((N-1))); do
  envpanns/bin/python src/b69_panns_sed.py preprocessing data/sed_feats $O score --shard $s/$N > $O/shard$s.log 2>&1 &
done
wait
envpanns/bin/python src/b69_panns_sed.py preprocessing data/sed_feats $O merge || exit 1
env/bin/python src/b60_sed_intervals.py data/sed_feats $O results/plan48/eval_panns low
echo ALLDONE $(date)
