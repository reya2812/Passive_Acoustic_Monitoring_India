#!/bin/bash
#SBATCH --job-name=pam_bneval
#SBATCH --partition=rtx
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=results/step3/slurm_bn_%j.out
# Doc 36 bird-specialist branch: step-3 system (V5 detector boxes) with vs without BirdNET as an extra learned feature.
cd ~/pam_india
PY=env/bin/python; R=preprocessing; O=results/step3/v2
mkdir -p $O/scores_bn
ln -sf $PWD/$O/scores/V5_shard* $O/scores_bn/
ln -sf $PWD/results/birdnet/scores/BN_shard* $O/scores_bn/
$PY src/b47_oracle_eval.py $R results/team_baselines results/learned_fusion $O/scores_bn $O/eval_bn
$PY src/b56_compare_systems.py $R $O/eval_bn/scores_V5.npz $O/eval_bn/scores_V5_BN.npz
echo ALLDONE $(date)
