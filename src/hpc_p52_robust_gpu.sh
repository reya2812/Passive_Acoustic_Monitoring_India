#!/bin/bash
#SBATCH --job-name=pam_p52B_gpu
#SBATCH --gres=gpu:1
#SBATCH --partition=rtx
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=results/plan52/slurm_Bgpu_%j.out
# Doc 52 test B: CRNN retrained with cross-recording background mixing (CPU), gate, then full system.
cd ~/pam_india; mkdir -p results/plan52
PY=env/bin/python; O=results/plan52
nvidia-smi -L
[ -f $O/Ta_r/P_test_region.npy ] || $PY src/b59_sed_train.py data/sed_feats $O/Ta_r --train det --robust > $O/Ta_r.log 2>&1 || exit 1
$PY src/b60_sed_intervals.py data/sed_feats $O/Ta_r $O/eval_Ta_r > $O/eval_Ta_r.log 2>&1 || exit 1
[ -f $O/Tb_r/P_test_region.npy ] || $PY src/b59_sed_train.py data/sed_feats $O/Tb_r --train det,fit --robust > $O/Tb_r.log 2>&1 || exit 1
$PY src/b60_sed_intervals.py data/sed_feats $O/Tb_r $O/eval_Tb_r > $O/eval_Tb_r.log 2>&1 || exit 1
grep GATE $O/eval_Ta_r.log $O/eval_Tb_r.log
echo ALLDONE $(date)
