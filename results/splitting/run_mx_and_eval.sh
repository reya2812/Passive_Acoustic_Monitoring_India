#!/bin/zsh
# Waits for FB+TP, re-times MixIT on an idle machine (doc 27 timing note), runs MX per the fixed rule, then evaluates.
cd "<project>"
L=results/splitting/progress.log; O=results/splitting/scores; M=data/baselines/name_map/name_map.csv; R=team_repo/preprocessing
while ! grep -q ALLDONE $L 2>/dev/null; do sleep 60; done
caffeinate -i -s .venv_tf/bin/python src/b43_mixit_s0.py $R models/bird_mixit/output_sources8 results/splitting/s0_idle > results/splitting/s0_idle.log 2>&1
SPD=$(.venv312/bin/python -c "import json;print(json.load(open('results/splitting/s0_idle/s0.json'))['median_sec_per_window'])")
FAST=$(.venv312/bin/python -c "print(1 if $SPD <= 2.0 else 0)")
if [[ $FAST == 1 ]]; then SPL=""; echo "S0 idle ${SPD}s -> MX full (Track A+B)" >> $L; else SPL="--splits test,test_region"; echo "S0 idle ${SPD}s -> MX Track A only (test+test_region)" >> $L; fi
pids=()
for s in 0 1 2 3; do
  caffeinate -i -s .venv_tf/bin/python src/b41_split_scores.py $R $M $O MX --shard $s/4 --threads 2 --mixit models/bird_mixit/output_sources8 ${=SPL} > results/splitting/MX_shard$s.log 2>&1 &
  pids+=($!)
done
for p in $pids; do wait $p; done
echo "MX finished" >> $L
caffeinate -i -s .venv312/bin/python src/b42_split_ensemble.py $R results/team_baselines results/learned_fusion $O results/splitting/eval > results/splitting/eval_stdout.log 2>&1
echo "EVAL finished $?" >> $L
