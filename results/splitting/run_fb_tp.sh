#!/bin/zsh
cd "<project>"
O=results/splitting/scores; M=data/baselines/name_map/name_map.csv; R=team_repo/preprocessing
for K in FB TP; do
  pids=()
  for s in 0 1 2 3; do
    caffeinate -i -s .venv312/bin/python src/b41_split_scores.py $R $M $O $K --shard $s/4 --threads 2 > results/splitting/${K}_shard$s.log 2>&1 &
    pids+=($!)
  done
  for p in $pids; do wait $p; done
  echo "$K finished" >> results/splitting/progress.log
done
echo ALLDONE >> results/splitting/progress.log
