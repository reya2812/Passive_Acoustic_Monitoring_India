#!/bin/bash
#SBATCH --job-name=pam_p52B_sys
#SBATCH --partition=rtx
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=results/plan52/slurm_B_%j.out
# Doc 52 test B: CRNN retrained with cross-recording background mixing (CPU), gate, then full system.
cd ~/pam_india; mkdir -p results/plan52
PY=env/bin/python; O=results/plan52
export OMP_NUM_THREADS=32 MKL_NUM_THREADS=32
grep GATE $O/eval_Ta_r.log $O/eval_Tb_r.log
G=$($PY -c "import json;print(json.load(open('$O/eval_Tb_r/metrics.json')).get('gate','PROCEED'))"); echo "gate $G"
if [ "$G" = "STOP" ]; then echo "GATE STOP: full system not run (doc 52)"; echo ALLDONE $(date); exit 0; fi
bash src/hpc_fullsys_cpu.sh $O/eval_Ta_r $O/eval_Tb_r crnn_robust
echo ALLDONE $(date)
