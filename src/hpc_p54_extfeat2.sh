#!/bin/bash
#SBATCH --job-name=pam_p54_extfeat2
#SBATCH --partition=rtx
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --output=results/plan54/slurm_extfeat2_%j.out
# Doc 54 test 1, step 1 (amendment 2): Peru only, the one site that downloaded (Zenodo slowed to ~10 KB/s for the rest).
cd ~/pam_india; PY=env/bin/python; O=results/plan54; X=/scratch/$USER/ext_sites
[ -f $O/ext/ids_ext.csv ] || $PY src/b75_ext_sites.py $X $O/ext --sites peru > $O/extfeat.log 2>&1 || exit 1
tail -3 $O/extfeat.log; echo ALLDONE $(date)
