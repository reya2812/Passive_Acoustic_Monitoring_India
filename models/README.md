# Pretrained models

These are the third-party pretrained weights the project uses. The files are too large for git (Perch alone is 409 MB), so they are in **`models.zip` on the [v1.0 release](https://github.com/reya2812/Passive_Acoustic_Monitoring_India/releases/tag/v1.0)**. Unzip it in the repository root to restore this folder.

| Folder / file | What it is | Used by | Source and licence |
|---|---|---|---|
| `perch_v2_onnx/perch_v2.onnx` | Google's **Perch 2.0**, frozen: log-mel front end, EfficientNet-B3, 1,536-d embedding, about 15,000 class logits | `src/b02_extract_perch.py`, `src/b11_extract_team.py` and every later step | Google's official ONNX export of Perch v2 (Kaggle Models). SHA-256 in `perch_v2.onnx.sha256` |
| `perch_v2_onnx/labels.csv`, `perch_v2_ebird_classes.csv` | Perch's output classes | `src/b03_name_map.py` | as above |
| `bird_mixit/output_sources8/` | Bird **MixIT** source-separation model (8 output sources) | `src/b84_mixit.py`, `src/b85_mixit_fit.py` | [google-research/sound-separation](https://github.com/google-research/sound-separation/tree/master/models/bird_mixit), Apache 2.0 (`bird_mixit/LICENSE`) |
| `yolo11n.pt`, `yolo11s.pt` | Ultralytics **YOLO11** (nano, small), COCO-pretrained starting points for our call detectors | `src/b50_det_train.py` | [Ultralytics](https://github.com/ultralytics/ultralytics), AGPL-3.0 |

Our own **trained** models are in `results/`, for example the YOLO call detector (`results/detector/hpc/yolo_s/weights/best.pt`) and the time-only CRNN detectors (`results/time_detector/hpc/Ta/best.pt`, `Tb/best.pt`).
