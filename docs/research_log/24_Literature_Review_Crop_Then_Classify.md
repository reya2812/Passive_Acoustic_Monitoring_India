# Literature review: "find the event, crop it, then classify it" in audio

*Written 18 November 2026, before the crop-naming pilot (doc 23) is run. Sources were found by web search. Numbers come from abstracts, docs or secondary summaries; they were not re-checked against full papers.*

## Short answer

- **Crop-then-classify (a two-stage pipeline: detect, then classify) is common in bioacoustics, speech and general sound event detection.**
  - In bioacoustics, two-stage systems often beat one-stage multi-class models: ANIMAL-SPOT, BirdVoxDetect, killer whale cascades, the Doñana bird detector.
  - In speech, the same pattern is voice activity detection (finding where speech is) → speaker or keyword model, and speaker diarization (segment → embed → cluster).
- **Five lessons from the literature apply directly to our pilot:**
  1. **Short segments give worse embeddings.** This is a consistent finding in speaker diarization, where segments under about 1.5 s are filtered out or down-weighted. Our median bird call is 1.44 s.
  2. **Zero-padding is the least recommended way to fill a fixed input.** Practitioners repeat (loop) the clip or keep real context instead. Our doc 23 primary uses zero-padding.
  3. **The detector caps the whole system.** A call the first stage misses cannot be recovered later. Simple energy detectors fire on insects and speech, and segmentation is fragile in noise (frog study, 2020).
  4. **The best systems combine, not replace.** MixIT (an unsupervised source-separation model) bird classification takes the max over the separated tracks *and* the original audio. Cascades let stage 2 say "not sure" instead of guessing.
  5. **Time-only crops cannot split simultaneous calls.** That needs time-frequency boxes, separation, or onset-based detectors (Voxaboxen). We *do* have frequency bounds for every bird box, so a **band-limited crop** can be tested cheaply.
- **Recommendation:** run doc 23, but **amend it before running** (allowed, since nothing has run):
  - switch the primary crop from zero-padded to *repeated* or *in-context*;
  - add the band-limited crop and a crop+window combination as reported variants;
  - add a "shifted window" baseline.

  See §4.

---

## 1. Bioacoustics

| Work | How it crops / segments | How it classifies | Finding |
|---|---|---|---|
| **ANIMAL-SPOT** (Sci. Rep. 2022) [AnimalSpot] | Stage 1: target-vs-noise detector over the recording | Stage 2: multi-class on detected segments | **Two-stage beat single-stage** multi-class (~95% species accuracy); tested across many species |
| **BirdVoxDetect** (IEEE/ACM 2024; PLoS ONE 2019) [BirdVox], [PCEN] | Sensor-fault filter → CNN detector (PCEN front end) finds flight calls | Multitask CNN for family / genus / species on each call | Ran on 6,672 h; errors traced to sensor faults and misdetections |
| **Killer whale cascade** (2026 preprint) [Orca] | Stage 1 flags call windows | Stage 2 assigns ecotype **with abstention** ("Unassigned" if calibrated confidence is low) | Not every call carries enough information, so forcing a label is worse than abstaining |
| **Doñana bird song detector** (2025) [Donana] | YOLOv8 on spectrograms finds song segments | Separate species classifiers on the segments | Detection first, then naming |
| **Bird calls in dense soundscapes** (2026 preprint) [TFloc] | YOLO11 / SAM 3 / RF-DETR vs an energy detector | — | **Missed events cannot be recovered later; false alarms burden the classifier.** The energy detector fired on insects and speech; learned detectors did not. |
| **Pied tamarin one-class detector** (2025) [Tamarin] | One-class detector rejects non-target sounds | Embedding + occupancy model downstream | Detection as a filter before modelling |
| **Frogs: syllable segmentation vs sliding window** (Xie et al. 2020, *Expert Syst. Appl.*) [Xie2020] | Adaptive-threshold syllable segmentation vs fixed sliding windows | CNN-LSTM | **The sliding window was more robust in noise**; segmentation quality depends heavily on background noise |
| **TweetyNet** (eLife 2022) [Tweety] | **Segmentation and labelling in one network** (frame-level) | Same network | Separate segment-then-label pipelines produced false positives on non-syllable segments; joint training avoided this |
| **Voxaboxen** (DCASE / NeurIPS 2025) [Voxaboxen] | Predicts each call's onset + duration + class from a self-supervised encoder | Same model | Handles **overlapping** calls, which frame-based or crop-based methods merge |
| **DCASE few-shot bioacoustics** (Task 5, 2021–24) [DCASE-T5] | 5 labelled event crops per class | Prototypical networks on event embeddings | Event crops make good **class prototypes** for rare classes |
| **BirdNET** [BirdNET-crop], [BirdNET-overlap] | Fixed 3 s windows. Training "crop modes": centre, first, segments, or "smart" (strongest energy peaks) | 3 s classifier | A global assessment found that **overlapping windows (2 s overlap) consistently improved recall**: calls at window edges get caught |
| **Perch agile modelling** (2025) [Agile] | Fixed 5 s windows; embeddings searched by example | Linear classifier on embeddings | Perch is designed around 5 s windows, not variable crops |

## 2. Speech

| Work | Pattern | Lesson for us |
|---|---|---|
| **Speaker diarization** (pyannote, VBx and others) [Diar-VBx], [Diar-Once], [Diar-2019] | Segment speech → embed each segment → cluster | **Short segments give lower-quality embeddings and often contain overlap.** Systems drop or down-weight segments under ~1.5 s, then reassign them using neighbouring context. |
| **Cascade keyword spotting** (Google 2017) [KWS] | Small always-on stage → larger stage → speaker check | Cascades cut false alarms 5–10× at small recall cost. Errors compound if stages are trained separately. |
| **Voice activity detection front ends** [DKU] | Find speech first, then run speaker ID | Standard everywhere; the classifier only sees speech regions |

## 3. General sound event detection

| Work | Pattern | Finding |
|---|---|---|
| **R-CRNN** (Interspeech 2018) [RCRNN] | Region proposals (as in Faster R-CNN) on audio → classify each proposal | Roughly halved the event error rate vs a region-based baseline on DCASE 2017 (authors' claim) |
| **Faster R-CNN-LSTM two-stage SED** (Interspeech 2020) [Park2020] | Proposals → second-stage decoding for overlapping events | F1 97.5% vs 91.9% for the first stage alone (DCASE 2019 T3) |
| **DCASE Task 4 two-stage systems** (2022) [DCASE-T4] | Tag the clip first → use the tags as pseudo-labels for frame-level detection | Two stages help with weak labels |
| **Padding short clips** [FewData], [MultiModal] | Repeat-pad (or loop) short clips to the model's fixed input | No controlled study found, but **practitioners prefer repeating over zeros**, so the model never sees empty filler |

## 4. What this means for our crop-naming pilot (doc 23)

**Risks the literature flags, and what to do before running:**

| Risk | Evidence | Change to doc 23 (before any run) |
|---|---|---|
| **Zero-padded silence is out of distribution for Perch** (it was trained on 5 s field audio) and `perch_normalize` will boost a quiet crop to full scale | Repeat / loop padding preferred [FewData], [MultiModal]; Perch built for 5 s windows [Agile] | Make the **primary crop "in-context"**: keep the full 5 s centred on the call, with audio outside the box turned down by 20 dB (V2). Zero-padding becomes a reported variant. Alternative primary: the repeated crop (V3). |
| **Short crops embed poorly** | Diarization: segments under ~1.5 s degrade [Diar-VBx], [Diar-2019]. Our median bird box is 1.44 s. | Already reported by length. Add: **G1 must hold for boxes ≥ 0.5 s**; shorter boxes reported only. |
| **Centring alone might be the whole gain** | BirdNET: shifted / overlapping windows catch calls at edges [BirdNET-overlap] | Add a baseline: **the 5 s window centred on the call, nothing turned down**. If it matches the crop, the gain comes from position, not from cropping. |
| **Simultaneous calls can't be split in time** | Voxaboxen, Park 2020: overlap needs time-frequency or onset methods | Add variant **V5, band-limited crop**: in-context crop plus a band-pass filter to the box's f_low–f_high (all bird boxes have frequency bounds). Report it on `time_only` windows, where species overlap in time but not frequency. |
| **Replacing the window score loses context** | MixIT max over separated + original [MixIT]; cascades abstain [Orca] | Add variant **V6 = average of crop and window scores**, reported for G2. |
| **The automatic detector will cap any gain** | [TFloc], [Xie2020] | Out of scope (oracle pilot). If GO, the next step must report how many calls the detector misses. |

**Ideas worth keeping beyond the pilot:**
- **Rare species:** build per-species *prototypes from training-call crops* (DCASE Task 5 style) instead of window embeddings. 49 of 83 test species come from one recording.
- **"Not sure" output** (killer whale cascade): when the crop and window disagree, or the crop is very short, fall back to the window score.
- **For the report:** our approach is the standard detect-then-classify pattern. The novelty claim, if the pilot passes, is narrow: *frozen Perch 2.0 on oracle call crops vs whole windows, on Indian multi-taxon soundscapes, separating co-occurring species*. It is not a new method.

## Sources

- [AnimalSpot] ANIMAL-SPOT, Sci. Rep. 2022 — https://www.nature.com/articles/s41598-022-26429-y
- [BirdVox] BirdVoxDetect — https://experts.illinois.edu/en/publications/birdvoxdetect-large-scale-detection-and-classification-of-flight-/ ; https://pypi.org/project/birdvoxdetect/
- [PCEN] Lostanlen et al. 2019 — https://arxiv.org/pdf/1905.08352
- [Orca] Two-stage killer whale detection + ecotype cascade — https://arxiv.org/pdf/2609.01792
- [Donana] Bird song detector, Doñana — https://arxiv.org/pdf/2503.15576
- [TFloc] Time-frequency localization of bird calls in dense soundscapes — https://arxiv.org/pdf/2606.10407
- [Tamarin] One-class detector, pied tamarin — https://www.biorxiv.org/content/10.1101/2025.10.11.681843.full.pdf
- [Xie2020] Syllable-segmentation vs sliding-window — https://www.sciencedirect.com/science/article/abs/pii/S0957417420302141
- [Tweety] TweetyNet, eLife 2022 — https://elifesciences.org/articles/63853
- [Voxaboxen] Robust detection of overlapping bioacoustic sound events — https://export.arxiv.org/pdf/2503.02389 ; https://github.com/earthspecies/voxaboxen
- [DCASE-T5] Few-shot bioacoustic event detection reports — https://dcase.community/documents/challenge2021/technical_reports/DCASE2021_Tang_54_task5.pdf
- [BirdNET-crop] BirdNET-Analyzer crop modes — https://birdnet-team.github.io/BirdNET-Analyzer/implementation-details/crop-modes.html
- [BirdNET-overlap] Global assessment of BirdNET settings (Ibis) — https://napier.ac.uk/-/media/worktribe/output-4294834/optimisation-of-passive-acoustic-bird-surveys-a-global-assessment-of-birdnet-settings.ashx
- [Agile] The Search for Squawk: agile modeling — https://arxiv.org/pdf/2505.03071
- [AVES] AVES — https://arxiv.org/pdf/2210.14493
- [Diar-VBx] VBx for neural + clustering diarization — https://arxiv.org/pdf/2510.19572
- [Diar-Once] Segment-level speaker reassignment — https://arxiv.org/pdf/2406.03155
- [Diar-2019] Enhancements for audio-only diarization — https://arxiv.org/pdf/1909.00082
- [KWS] Cascade keyword spotting — https://arxiv.org/pdf/1712.03603
- [DKU] DKU speech activity detection + speaker ID — https://sites.duke.edu/dkusmiip/files/2022/11/The-DKU-Speech-Activity-Detection-and-Speaker-Identification-Systems.pdf
- [RCRNN] R-CRNN — https://arxiv.org/pdf/1808.06627
- [Park2020] Two-stage Faster R-CNN-LSTM SED — https://www.isca-archive.org/interspeech_2020/park20b_interspeech.html
- [DCASE-T4] DCASE 2022 Task 4 two-stage report — https://dcase.community/documents/challenge2022/technical_reports/DCASE2022_Li_56_t4.pdf
- [FewData] Training neural audio classifiers with few data (repeat-pad) — https://arxiv.org/pdf/1810.10274
- [MultiModal] Multi-modal bird-song identification (looping short files) — https://arxiv.org/pdf/1811.04448
- [MixIT] Improving bird classification with unsupervised sound separation — https://research.google/pubs/improving-bird-classification-with-unsupervised-sound-separation/
