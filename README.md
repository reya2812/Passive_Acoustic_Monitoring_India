# Passive Acoustic Monitoring India (PAM India)

**Deep Learning Project · Group 33** · Aditya Arora, Reya Saigal, Rohan Goyal, Vir Dang, Vedant Kapoor

Given a 5-second field recording from an Indian forest, **which of 362 species are calling?** Birds, frogs, mammals and insects often call at the same time, and the louder calls hide the quieter ones. We build on Google's frozen **Perch 2.0** and add three ideas that raise test cmAP from **0.581 to 0.650** and recall from **0.31 to 0.57**, including on a state the model never saw in training.

## Video

[![PAM India final video on YouTube: click to play](https://img.youtube.com/vi/6wQ6EHPwGv8/maxresdefault.jpg)](https://youtu.be/6wQ6EHPwGv8)

**[Watch on YouTube](https://youtu.be/6wQ6EHPwGv8)** (6:50) · [download the 1080p file](https://github.com/reya2812/Passive_Acoustic_Monitoring_India/releases/download/v1.0/PAM_India_Final_Video.mp4) · [subtitles (.srt)](https://github.com/reya2812/Passive_Acoustic_Monitoring_India/releases/download/v1.0/PAM_India_Final_Video.srt)

All five of us present our part, in order: Vir (introduction and dataset), Rohan (the Perch baseline and where it fails), Reya (learned fusion and the two-branch model), Aditya (detectors, why they failed, and the grid) and Vedant (results and summary). The video has subtitles and is made entirely from the code in [`video_deck/`](video_deck).

## The task

| | |
|---|---|
| **Input** | 5 s of audio, shown as a mel spectrogram (time across, pitch up) |
| **Output** | a yes/no score for each of **362 species** |
| **Main metric** | **cmAP**: average precision per species, averaged over species. 95% confidence intervals come from a bootstrap over recordings |
| **Also reported** | calibrated precision, recall and F1, and cmAP on **Jharkhand**, a state held out as an unseen region |

## Data

The **India Ecoacoustics Network (IEN)**, Type A: 1,703 ten-minute recordings from 22 states and UTs by 35 volunteers, with about 36,000 boxes drawn around calls (67,000 five-second clips).

- **Hard because:** 46% of clips have no labelled call, half the species have fewer than 20 calls, one labelled clip in seven holds two or more species, and labels are incomplete.
- **Splits:** by volunteer, so no recorder or site leaks between train, validation and test. Jharkhand is held out entirely.
- **The audio is not in this repo** (27.5 GB, published by IEN). Download it from Zenodo (record 18743214) and prepare it with the team's pipeline in [`preprocessing/`](preprocessing), as its [README](preprocessing/README.md) explains. Our own derived tables are included in [`data/`](data): the call-level boxes, the IEN-to-Perch label map and the 5 s window index with labels.

## Approach

**Baseline: Perch 2.0, frozen.** Five seconds of audio becomes a log-mel spectrogram, an EfficientNet-B3 turns it into a 1,536-number embedding, and a linear classifier scores almost 15,000 species worldwide. On our test set it scores **0.581 cmAP**, but recall is only **0.31**: when another species calls at the same time recall falls to 0.16, frogs and rare species are almost never found, and on Jharkhand almost a third of empty clips get a false alarm.

**Innovation 1: learned fusion.** Our own small head, trained on Perch's embeddings, knows Indian frogs and local calls. For every species we learn two non-negative weights, how much to trust Perch and how much to trust our head, and a taxonomic penalty lets rare species borrow from related ones. Recall 0.31 → 0.49, F1 0.44 → 0.63.

**Innovation 2: our two-branch model.** Our own idea: look at every clip in two ways.

```mermaid
flowchart LR
    clip["5 s clip"] --> A["Branch A: Perch on the full clip<br/>(plus our head)"]
    clip --> split["Branch B: split into calls"]
    split --> c1["close-up 1"] & c2["close-up 2"] & c3["close-up 3"]
    c1 & c2 & c3 --> P["Perch on each close-up,<br/>then max + mean"]
    A --> F["Learned fusion<br/>(per-species weights)"]
    P --> F
    F --> out["362 species scores"]
```

Each close-up keeps one call in place and turns the rest of the clip down by 20 dB, so a loud call can no longer mask a quiet one. With call boxes drawn by humans this adds **+0.063 cmAP** [+0.038, +0.082], the biggest single gain of the project.

**What failed, and why.** At test time there are no human boxes, so we trained six call detectors (YOLO, CRNN, RT-DETR, BirdNET, a learned combination, and a CRNN with extra data). Their recall rose from 0.17 to 0.45, but the full-system gain stayed **about zero**. Splitting the human calls into those a detector found and those it missed shows why: the found calls were worth −0.008, the missed ones **+0.046**. Detectors find the loud, clear calls Perch already hears; the value is in the faint, overlapping ones they skip.

**Innovation 3: drop the detector, use a grid.** Cut every clip into 1 s pieces every 0.5 s (nine pieces), give each the same close-up through Perch, and add **BirdNET**, a bird specialist, to the same learned fusion. Nothing can be skipped and there is nothing to train. Against the same system without the grid: **+0.034 cmAP** [+0.011, +0.045]. This is our final model.

## Results

Test set, on the 341 species Perch can score, so every system is compared on the same species:

| | Perch 2.0 alone | Baseline (our head) | Learned fusion | **Final model** | Final − Perch [95% CI] |
|---|---|---|---|---|---|
| cmAP | 0.581 | 0.398 | 0.609 | **0.650** | **+0.069** [+0.027, +0.082] |
| Jharkhand cmAP (unseen region) | 0.418 | 0.289 | 0.422 | **0.472** | **+0.054** [+0.015, +0.086] |
| Precision (calibrated) | 0.78 | 0.59 | **0.88** | 0.86 | |
| Recall (calibrated) | 0.31 | 0.41 | 0.49 | **0.57** | |
| F1 (calibrated) | 0.44 | 0.48 | 0.63 | **0.68** | |

Every decision rule was written down before its result was seen, and the final model was picked on validation, never on test. The full numbers are in [`docs/research_log/60_All_Results.md`](docs/research_log/60_All_Results.md).

## Repository layout

```
preprocessing/        the team's IEN pipeline: indexing, cleaning, splits, 5 s windows, export (see its README)
src/                  experiments: Perch feature extraction, baselines, fusion, call branch, detectors, grid, evaluation
  b01–b90_*.py          one script per experiment, numbered in the order we ran them
  hpc_*.sh              Slurm job scripts used to run the heavy steps on the university cluster
docs/
  research_log/         60 dated notes (plans, results, decisions); start with 59_Final_Report.md and 60_All_Results.md
  *.md, *.pdf           early planning documents (datasets, novelty, architecture, viva)
video_deck/
  PAM_India_Animated_Video.html   the animated presentation (open in a browser; Space plays, arrows jump between scenes)
  PAM_India_Video_Deck.html       the same story as a static slide deck
  PAM_India_Final_Video.srt       subtitles
  Video_Script.md                 narration script with on-screen cues
  img/, make_*.py                 spectrogram images and the scripts that make them from the data
  render/                         renders the final video (see below)
results/              every experiment's output, one folder per experiment: metrics (JSON), tables (CSV), run logs,
                      figures, score arrays, and our trained detectors (e.g. detector/hpc/yolo_s/weights/best.pt)
models/               README for the third-party pretrained weights (Perch 2.0, bird MixIT, YOLO11)
data/                 our derived tables: call-level boxes, IEN-to-Perch label map, 5 s window index
requirements-baselines.txt        Python packages for src/
```

### Large files: on the release

GitHub does not allow files over 100 MB in a repository, so the largest files are attached to the [**v1.0 release**](https://github.com/reya2812/Passive_Acoustic_Monitoring_India/releases/tag/v1.0) instead. Download them and unzip each one in the repository root; the files land in the right folders.

| File | Size | What it contains |
|---|---|---|
| `PAM_India_Final_Video.mp4` | 289 MB | the final video |
| `results_large_part1.zip` | 1.8 GB | the 3 biggest result arrays (spatial-pilot PCA cells, PU-pilot and learned-fusion scores) |
| `results_large_part2.zip` | 1.5 GB | the other 25 result files over 25 MB (score arrays of each experiment, detector predictions) |
| `models.zip` | 0.5 GB | the third-party pretrained weights described in [`models/README.md`](models/README.md) |

With these, `results/` and `models/` are complete. Only the IEN audio and the feature caches computed from it (about 24 GB, rebuilt by the pipeline) are not on GitHub.

## Running it

1. **Python environment** (Python 3.12):
   ```bash
   python3 -m venv .venv && source .venv/bin/activate
   pip install -r requirements-baselines.txt -r preprocessing/requirements.txt
   ```
2. **Data:** download IEN Type A and run the preprocessing pipeline as described in [`preprocessing/README.md`](preprocessing/README.md).
3. **Experiments:** the scripts in `src/` are numbered in the order we ran them. Each starts with a short description of what it does and which note in `docs/research_log/` it belongs to. The main path to the final model is:
   - `b02_extract_perch.py` and `b03_name_map.py`: run Perch on every window and map its labels to IEN species
   - `b11_extract_team.py` and `b12_team_baselines.py`: the baselines under the team protocol
   - `b30_learned_fusion.py` and `b31_calibrate_learned_fusion.py`: Innovation 1
   - `b46_box_scores.py` and `b47_oracle_eval.py`: Innovation 2 with human call boxes
   - `b49`–`b53`, `b67`, `b72`, `b74`: the detectors
   - `b54_birdnet_scores.py`, `b83_grid.py` and `b86_grid_v5.py`: BirdNET and the 1 s grid (final model)
   - `b89_benchmark_rescore.py`: the results table above

   The heavy steps ran on a Slurm cluster with the matching `hpc_*.sh` scripts.

### Rebuilding the video

macOS only (it uses Swift and AVFoundation), plus Node 22+ and Playwright's Chromium (`npx playwright install chromium`). Put the five recordings in `video_deck/recordings/` as `DL1.mov` … `DL5.mov`, then:

```bash
video_deck/render/build.sh
```

It renders the animation frame by frame with each speaker in the face-cam corner, adds name tags and subtitles, cleans the voice track (Apple's on-device voice isolation, EQ, even loudness, lips kept in sync) and writes `video_deck/PAM_India_Final_Video.mp4`. To change a subtitle, edit `video_deck/render/subtitles.json` and run the build again.

## Acknowledgements

- **Data:** the India Ecoacoustics Network and its volunteers.
- **Models:** Google's Perch 2.0 and BirdNET (Cornell Lab of Ornithology / Chemnitz University of Technology).
- **Bird photos in the video:** Wikimedia Commons (Mildeep, Rehman Abubakr, Shantanu Kuveskar, Davidvraju, CC BY-SA 4.0; Donald Hobern, CC BY 2.0).
