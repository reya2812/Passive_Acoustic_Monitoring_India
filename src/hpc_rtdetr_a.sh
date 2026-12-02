#!/bin/bash
#SBATCH --job-name=pam_rtdetr_a
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --requeue
#SBATCH --output=results/plan48/slurm_rtdetr_a_%j.out
# Doc 48 WP4: RT-DETR-l fine-tuned on all-taxa call boxes, det half of train (honest boxes for train_fit).
cd ~/pam_india
nvidia-smi -L; export YOLO_CONFIG_DIR=~/pam_india/.ultralytics
D=data/detector_v2_all; O=results/plan48/rtdetr
[ -f $D/data.yaml ] || env/bin/python src/b67_det_alltaxa.py preprocessing data/derived/call_level/boxes_call_level.csv data/detector_v2 $D || exit 1
env/bin/python src/b50_det_train.py $D models/rtdetr-l.pt $O --yaml data.yaml --imgsz 1024 --batch 8 --epochs 25 --patience 8 --mixup 0.1 --amp 0 --optimizer AdamW --lr0 0.0001 --resume --name rtdetr_a2 || exit 1
env/bin/python src/b51_det_eval.py $D $O/rtdetr_a2/weights/best.pt $O/eval_rtdetr_a 1024
echo ALLDONE $(date)
