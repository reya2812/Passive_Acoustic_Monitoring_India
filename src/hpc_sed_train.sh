#!/bin/bash
#SBATCH --job-name=pam_sedtrain
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=results/time_detector/slurm_train_%j.out
# Doc 42: train Ta (det) then Tb (det,fit), intervals + gate for each.
cd ~/pam_india
PY=env/bin/python; T=results/time_detector
nvidia-smi -L
$PY src/b59_sed_train.py data/sed_feats $T/Ta --train det || exit 1
$PY src/b60_sed_intervals.py data/sed_feats $T/Ta $T/eval_Ta
$PY src/b59_sed_train.py data/sed_feats $T/Tb --train det,fit || exit 1
$PY src/b60_sed_intervals.py data/sed_feats $T/Tb $T/eval_Tb
echo ALLDONE $(date)
