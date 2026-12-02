#!/bin/bash
#SBATCH --job-name=pam_dettrain
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=results/detector/slurm_train_%j.out
# Doc 33: train the bird call detector, then evaluate it against the human boxes. Starts when any GPU frees up.
cd ~/pam_india
nvidia-smi -L
export YOLO_CONFIG_DIR=~/pam_india/.ultralytics
env/bin/python -c "import torch; assert torch.cuda.is_available(), \"no GPU visible to torch\"; print(\"torch GPU:\", torch.cuda.get_device_name(0))" || exit 1
env/bin/python src/b50_det_train.py data/detector models/yolo11s.pt results/detector
env/bin/python src/b51_det_eval.py data/detector results/detector/yolo_s/weights/best.pt results/detector/eval
echo ALLDONE $(date)
