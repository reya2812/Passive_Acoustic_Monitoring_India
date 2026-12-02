#!/bin/bash
#SBATCH --job-name=pam_p52B
#SBATCH --partition=rtx
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=results/plan52/slurm_B_%j.out
# Doc 52 test B: CRNN retrained with cross-recording background mixing (CPU), gate, then full system.
cd ~/pam_india; mkdir -p results/plan52
PY=env/bin/python; O=results/plan52
export OMP_NUM_THREADS=32 MKL_NUM_THREADS=32
[ -f $O/Ta_r/P_test_region.npy ] || $PY src/b59_sed_train.py data/sed_feats $O/Ta_r --train det --robust > $O/Ta_r.log 2>&1 || exit 1
$PY src/b60_sed_intervals.py data/sed_feats $O/Ta_r $O/eval_Ta_r > $O/eval_Ta_r.log 2>&1 || exit 1
[ -f $O/Tb_r/P_test_region.npy ] || $PY src/b59_sed_train.py data/sed_feats $O/Tb_r --train det,fit --robust > $O/Tb_r.log 2>&1 || exit 1
$PY src/b60_sed_intervals.py data/sed_feats $O/Tb_r $O/eval_Tb_r > $O/eval_Tb_r.log 2>&1 || exit 1
grep GATE $O/eval_Ta_r.log $O/eval_Tb_r.log
G=$($PY -c "import json;print(json.load(open('$O/eval_Tb_r/metrics.json')).get('gate','PROCEED'))"); echo "gate $G"
if [ "$G" = "STOP" ]; then echo "GATE STOP: full system not run (doc 52)"; echo ALLDONE $(date); exit 0; fi
bash src/hpc_fullsys_cpu.sh $O/eval_Ta_r $O/eval_Tb_r crnn_robust
echo ALLDONE $(date)
