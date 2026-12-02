#!/bin/zsh
cd "<project>"
export PYTORCH_ENABLE_MPS_FALLBACK=1
caffeinate -i -s .venv_det/bin/python src/b50_det_train.py data/detector models/yolo11n.pt results/detector_mac --imgsz 320 --epochs 15 --patience 5 --batch 32 --name yolo_n320 --device mps --workers 4 > results/detector_mac/train.log 2>&1
echo "TRAIN EXIT $?" >> results/detector_mac/progress.log
caffeinate -i -s .venv_det/bin/python src/b51_det_eval.py data/detector results/detector_mac/yolo_n320/weights/best.pt results/detector_mac/eval 320 > results/detector_mac/eval.log 2>&1
echo "EVAL EXIT $?" >> results/detector_mac/progress.log
