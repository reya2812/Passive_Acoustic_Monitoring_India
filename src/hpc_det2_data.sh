#!/bin/bash
#SBATCH --job-name=pam_det2data
#SBATCH --partition=rtx
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=results/detector_v2/slurm_data_%j.out
# Doc 35: v2 spectrogram images (n_fft 512, hop 160, 1024x512, per-row median denoise).
cd ~/pam_india
env/bin/python src/b49_det_dataset.py preprocessing data/derived/call_level/boxes_call_level.csv data/detector_v2 --workers 32 --nfft 512 --hop 160 --iw 1024 --ih 512 --denoise
