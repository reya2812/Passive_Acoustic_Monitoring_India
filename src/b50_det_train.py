"""Doc 33: train the class-agnostic bird call detector (Ultralytics YOLO, small, COCO-pretrained).
Usage: python b50_det_train.py <dataset_dir> <weights.pt> <project_dir> [--epochs 100] [--batch 32]
"""
import argparse
from pathlib import Path

from ultralytics import YOLO, RTDETR

ap = argparse.ArgumentParser()
ap.add_argument("data"); ap.add_argument("weights"); ap.add_argument("project")
ap.add_argument("--epochs", type=int, default=50); ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--imgsz", type=int, default=640); ap.add_argument("--patience", type=int, default=10)
ap.add_argument("--name", default="yolo_s"); ap.add_argument("--device", default=None); ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--yaml", default="data.yaml"); ap.add_argument("--mixup", type=float, default=0.0)
ap.add_argument("--amp", type=int, default=1); ap.add_argument("--lr0", type=float, default=None); ap.add_argument("--optimizer", default="auto")
ap.add_argument("--resume", action="store_true")
a = ap.parse_args()
last = Path(a.project).resolve() / a.name / "weights" / "last.pt"
if a.resume and last.exists():                  # preempted job requeued -> continue from the last epoch
    print("resuming from", last, flush=True)
    try:
        (RTDETR if "rtdetr" in a.weights else YOLO)(str(last)).train(resume=True)
    except AssertionError as e:                  # already finished -> go on to evaluation
        print("nothing to resume:", e, flush=True)
    raise SystemExit(0)
m = RTDETR(a.weights) if "rtdetr" in Path(a.weights).name else YOLO(a.weights)
m.train(data=f"{a.data}/{a.yaml}", epochs=a.epochs, patience=a.patience, imgsz=a.imgsz, batch=a.batch, workers=a.workers, device=a.device,
        flipud=0.0, hsv_h=0.0, hsv_s=0.0, mixup=a.mixup, amp=bool(a.amp), optimizer=a.optimizer, **({"lr0": a.lr0} if a.lr0 else {}), close_mosaic=10, seed=1404, deterministic=False,
        project=str(Path(a.project).resolve()), name=a.name, exist_ok=True, plots=True, verbose=False)
