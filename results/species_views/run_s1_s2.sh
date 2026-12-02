#!/bin/zsh
# Doc 28: S1 (val views + gate) then, only if S1 says GO, S2 (test views, evaluated once). Not started automatically.
cd "<project>"
L=results/species_views/progress.log; O=results/species_views/scores; PY=.venv312/bin/python
echo "start $(date)" >> $L
for s in 0 1 2 3; do
  caffeinate -i -s $PY src/b44_species_views.py score $O --splits val --shard $s/4 --threads 2 > results/species_views/val_shard$s.log 2>&1 &
done
wait; echo "VAL views finished $(date)" >> $L
caffeinate -i -s $PY src/b45_species_views_eval.py s1 $O results/species_views/eval > results/species_views/s1_stdout.log 2>&1
GO=$($PY -c "import json;print(int(json.load(open('results/species_views/eval/s1.json'))['S1_GO']))")
echo "S1 finished GO=$GO $(date)" >> $L
if [[ $GO == 1 ]]; then
  for s in 0 1 2 3; do
    caffeinate -i -s $PY src/b44_species_views.py score $O --splits test,test_region --shard $s/4 --threads 2 > results/species_views/test_shard$s.log 2>&1 &
  done
  wait; echo "TEST views finished $(date)" >> $L
  caffeinate -i -s $PY src/b45_species_views_eval.py s2 $O results/species_views/eval > results/species_views/s2_stdout.log 2>&1
  echo "S2 finished $(date)" >> $L
fi
echo "ALLDONE $(date)" >> $L
