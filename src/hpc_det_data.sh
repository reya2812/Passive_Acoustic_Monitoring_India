#!/bin/bash
#SBATCH --job-name=pam_detdata
#SBATCH --partition=rtx
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=results/detector/slurm_data_%j.out
# Doc 33: spectrogram images + YOLO labels (CPU only).
cd ~/pam_india
env/bin/python src/b49_det_dataset.py preprocessing data/derived/call_level/boxes_call_level.csv data/detector --workers 32
