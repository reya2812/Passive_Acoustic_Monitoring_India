#!/bin/bash
#SBATCH --job-name=pam_det2b
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=07:00:00
#SBATCH --output=results/detector_v2/slurm_train_b_%j.out
# Doc 35: detector v2b (YOLO11s, 1024, data_full.yaml), then scoring against the human boxes.
cd ~/pam_india
nvidia-smi -L
export YOLO_CONFIG_DIR=~/pam_india/.ultralytics
env/bin/python -c "import torch; assert torch.cuda.is_available(); print('torch GPU:', torch.cuda.get_device_name(0))" || exit 1
env/bin/python src/b50_det_train.py data/detector_v2 models/yolo11s.pt results/detector_v2 --yaml data_full.yaml --imgsz 1024 --batch 16 --epochs 50 --patience 10 --name v2b
env/bin/python src/b51_det_eval.py data/detector_v2 results/detector_v2/v2b/weights/best.pt results/detector_v2/eval_v2b 1024
echo ALLDONE $(date)
