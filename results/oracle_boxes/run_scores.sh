#!/bin/zsh
cd "<project>"
O=results/oracle_boxes/scores; M=data/baselines/name_map/name_map.csv; R=team_repo/preprocessing; C=data/derived/call_level/boxes_call_level.csv
for K in SIL V5; do
  pids=()
  for s in 0 1 2 3; do
    caffeinate -i -s .venv312/bin/python src/b46_box_scores.py $R $M $C $O $K --shard $s/4 --threads 2 > results/oracle_boxes/${K}_shard$s.log 2>&1 &
    pids+=($!)
  done
  for p in $pids; do wait $p; done
  echo "$K finished $(date)" >> results/oracle_boxes/progress.log
done
echo ALLDONE >> results/oracle_boxes/progress.log
