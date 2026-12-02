#!/bin/bash
#SBATCH --job-name=pam_p57f
#SBATCH --partition=rtx
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=results/plan57/slurm_p57f_%j.out
# Doc 57 amendment 5: Bird MixIT separation (4 and 8 sources), Perch per source.
cd ~/pam_india; R=preprocessing; M=data/baselines/name_map/name_map.csv; O=results/plan57; N=16
export TF_CPP_MIN_LOG_LEVEL=2 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
for s in 4 8; do
  d=$(ls -d models/bird_mixit/output_sources$s)
  for k in $(seq 0 $((N-1))); do
    envtf/bin/python src/b84_mixit.py $R $M $d $s $O/mix$s --shard $k/$N --threads 2 > $O/mix${s}_$k.log 2>&1 &
  done
  wait
  for f in $O/mix${s}_*.log; do grep -q DONE $f || { echo "shard not finished: $f"; exit 1; }; done
  echo "MIX$s DONE $(date)"
done
echo ALLDONE $(date)
