#!/bin/bash
#SBATCH --job-name=pam_p52A2
#SBATCH --partition=rtx
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=results/plan52/slurm_A2_%j.out
# Doc 52 amendment (post hoc): UNION-F1 detector -> full system (CPU).
cd ~/pam_india
PY=env/bin/python; O=results/plan52
[ -f $O/union_f1_fit/pred_boxes.csv ] || $PY src/b72_det_union.py data/sed_feats results/time_detector/Ta results/time_detector/eval_Ta results/detector_v2/eval_v2a $O/union_f1_fit F1 > $O/union_f1_fit.log 2>&1 || exit 1
[ -f $O/union_f1_main/pred_boxes.csv ] || $PY src/b72_det_union.py data/sed_feats results/time_detector/Tb results/time_detector/eval_Tb results/detector_v2/eval_v2b $O/union_f1_main F1 > $O/union_f1_main.log 2>&1 || exit 1
bash src/hpc_fullsys_cpu.sh $O/union_f1_fit $O/union_f1_main union_f1
echo ALLDONE $(date)
