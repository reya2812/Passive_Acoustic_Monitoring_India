#!/bin/bash
#SBATCH --job-name=pam_sedfeat
#SBATCH --partition=rtx
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=results/time_detector/slurm_feats_%j.out
cd ~/pam_india
env/bin/python src/b58_sed_features.py preprocessing data/derived/call_level/boxes_call_level.csv data/sed_feats --workers 32
