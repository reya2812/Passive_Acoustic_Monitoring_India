#!/bin/bash
# Doc 52: full system (timing only) from a detector's eval dirs, CPU only (the one GPU slot is taken by RT-DETR).
# Args: <fit_eval_dir> <main_eval_dir> <tag>. Output in results/plan52/<tag>.
FIT=$1; MAIN=$2; TAG=$3
PY=env/bin/python; R=preprocessing; M=data/baselines/name_map/name_map.csv; C=data/derived/call_level/boxes_call_level.csv
T=results/team_baselines; LFD=results/learned_fusion; BN=results/birdnet/scores
O=results/plan52/$TAG; mkdir -p $O/scores; N=16
[ -f $O/det_boxes.csv ] || $PY src/b53_make_det_boxes.py $FIT $MAIN $O/det_boxes.csv --topk 10 || exit 1
[ -f $O/.band ] || $PY -c "import pandas as pd; B=pd.read_csv('$O/det_boxes.csv'); B.assign(f_low=0.0, f_high=16000.0).to_csv('$O/det_boxes.csv', index=False); print('timing only:', len(B))" && touch $O/.band
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
if ! $PY src/b61_audit_scores.py $R $C $O/scores V5 $O/det_boxes.csv > /dev/null 2>&1; then
for s in $(seq 0 $((N-1))); do
  $PY src/b46_box_scores.py $R $M $C $O/scores V5 --shard $s/$N --threads 2 --boxes_csv $O/det_boxes.csv > $O/V5_shard$s.log 2>&1 &
done
wait
fi
for r in 1 2; do $PY src/b61_audit_scores.py $R $C $O/scores V5 $O/det_boxes.csv && break; for s in $(seq 0 $((N-1))); do $PY src/b46_box_scores.py $R $M $C $O/scores V5 --shard $s/$N --threads 2 --boxes_csv $O/det_boxes.csv >> $O/V5_shard$s.log 2>&1 & done; wait; done
$PY src/b61_audit_scores.py $R $C $O/scores V5 $O/det_boxes.csv || exit 1
echo "scores done $(date)"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
$PY src/b47_oracle_eval.py $R $T $LFD $O/scores $O/eval > $O/b47.log 2>&1 &
$PY src/b66_birdnet_checks.py $R $T $LFD $O/scores $BN $O/wp3 > $O/wp3.log 2>&1 &
$PY src/b64_compare_table.py $R $T $LFD $BN $O/table --calls $TAG=$O/scores > $O/table.log 2>&1 &
wait
echo "FULLSYS $TAG DONE $(date)"
