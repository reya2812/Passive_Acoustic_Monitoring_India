#!/bin/bash
#SBATCH --job-name=pam_p52A
#SBATCH --partition=rtx
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=results/plan52/slurm_A_%j.out
# Doc 52 test A: YOLO v2 + CRNN union detector -> gate -> full system (CPU).
cd ~/pam_india; mkdir -p results/plan52
PY=env/bin/python; O=results/plan52
$PY src/b72_det_union.py data/sed_feats results/time_detector/Ta results/time_detector/eval_Ta results/detector_v2/eval_v2a $O/union_fit > $O/union_fit.log 2>&1 || exit 1
$PY src/b72_det_union.py data/sed_feats results/time_detector/Tb results/time_detector/eval_Tb results/detector_v2/eval_v2b $O/union_main > $O/union_main.log 2>&1 || exit 1
grep CHOSEN $O/union_fit.log $O/union_main.log
G=$($PY -c "import json;print(json.load(open('$O/union_main/metrics.json')).get('gate','PROCEED'))"); echo "gate $G"
if [ "$G" = "STOP" ]; then echo "GATE STOP: full system not run (doc 52)"; echo ALLDONE $(date); exit 0; fi
bash src/hpc_fullsys_cpu.sh $O/union_fit $O/union_main union
echo ALLDONE $(date)
