# Literature review: spectrogram-as-image methods, and which ones we can borrow (meeting point 7)

*Written 17 November 2026. Sources were found by web search; most numbers come from abstracts or the authors' repos, and are not re-checked against the full papers (marked "abstract" where that matters). Facts about our own data were checked directly in `data/team_export/tables/boxes.csv`.*

## Short answer

- **We already use the "audio → image" idea.** Perch 2.0 turns each 5 s window into a log-mel spectrogram (128 mel bins, 60 Hz–16 kHz, 500 frames) and runs an image CNN (EfficientNet-B3, ~12M parameters) on it [Perch 2.0]. Every method below works on the same kind of spectrogram image. The question is which *extra* idea to borrow.
- **There are four families of methods.**
  1. **Spectrogram classifiers** (one label set per clip). Examples: CNNs (PANNs, EfficientNet/Perch) and vision transformers (AST, PaSST, HTS-AT, BEATs).
  2. **Object detectors on spectrogram images.** They draw a box around each call in time and frequency. Examples: YOLO, Faster R-CNN, DETR / RF-DETR, and for bats BatDetect2. SEDT and YOHO are time-only versions for sound events.
  3. **Front ends and pre-processing.** Examples: PCEN instead of log-mel, and MixIT source separation.
  4. **Context and few-shot add-ons** on top of embeddings. Examples: sequence models over neighbouring windows, and prototype classifiers.
- **Best fits for our project, in order:**
  1. **A sequence model over neighbouring windows' Perch embeddings** (meeting point 5). It is cheap, runs on CPU and keeps Perch frozen.
  2. **A detector on bird spectrograms as a call localiser, with Perch naming each call** (meeting point 3). Our bird boxes all have time *and* frequency bounds (15,026 in train), so this is feasible.
  3. **Prototype / few-shot classifiers on Perch embeddings** for the many species we see in only one recording.
- **Not worth it now:**
  - **Fine-tuning AST / PaSST / BEATs / HTS-AT.** In bird benchmarks, general-audio models lose to Perch-style bird-trained models, and they need a GPU.
  - **FFT inputs for bats.** Our recordings stop at 16 kHz, and the test bats have no training data (details in section 4).

## 1. Spectrogram classifiers (the "image classification" route)

| Model | What it does with the spectrogram | Reported result | Relevance to us |
|---|---|---|---|
| **PANNs** (Kong et al. 2020) [PANNs] | CNN14 and others on log-mel. "Wavegram-Logmel" stacks a learned waveform image as a second channel. | AudioSet mAP 0.439 | The baseline family that Perch-style models replaced. The two-channel idea (log-mel + learned/linear spectrum) is the one part close to meeting point 6. |
| **AST** (Gong et al. 2021) [AST] | Cuts a 128-bin log-mel into 16×16 patches and feeds them to an **ImageNet-pretrained ViT** (DeiT). The RGB weights are averaged to one channel. | Showed that ImageNet pretraining was crucial | The clearest "treat audio as an image" paper. It needs a GPU to fine-tune and gives a clip label only. |
| **PaSST** (Koutini et al. 2021) [PaSST] | AST plus *patchout*: drops patches in training (faster, regularises) | AudioSet mAP ≈ 0.47–0.48 single model (varies by checkpoint) | Patchout is a cheap regulariser if we ever train a transformer. Not now. |
| **HTS-AT** (Chen et al. 2022) [HTS-AT] | Swin-style hierarchical transformer. A "token-semantic" layer gives **per-class maps over time**, so it localises events from weak (clip) labels. | 35% of AST's parameters, 15% of its training time (abstract) | The idea, a class map from weak labels, is what our spatial-attention pilot tried on frozen Perch. That pilot **failed** (doc 12), so this needs fine-tuning, not a head. |
| **BEATs** (Chen et al. 2023) [BEATs] | Self-supervised: predicts discrete "acoustic tokens" of masked patches | AudioSet mAP 48.6 single model (abstract) | A strong general-audio encoder. Also used as a feature extractor in DCASE few-shot bioacoustics. A possible second frozen embedding to fuse with Perch, but a heavy download/runtime. |
| **BirdSet benchmark** (Rauch et al. 2024) [BirdSet] | Compares EfficientNet, ConvNeXt, AST, EAT, wav2vec2 and Perch on bird soundscapes (5 s, multi-label, cmAP) | Perch led on cmAP/AUROC. General-audio models fine-tuned (AST) did worse than bird-trained ones (summary) | **The key evidence:** swapping Perch for a general-audio transformer is unlikely to help on our data. |
| **AudioProtoPNet** (Heinrich et al. 2024) [AudioProtoPNet] | ConvNeXt + a prototype layer. Each class has learned spectrogram-patch prototypes that you can look at and listen to. | Reports beating Perch on BirdSet (cmAP 0.42; latest arXiv version) | Interpretable "this window looks like these call parts". A prototype head on Perch's spatial features is a possible explainability add-on. |

## 2. Object detection on spectrogram images (the DETR angle)

These treat the spectrogram as a photo and draw a **box (t0, t1, f_low, f_high) around each call**. This is the only family that separates **two overlapping calls of the same species**, which a multi-hot window label cannot express (meeting point 3).

| Work | Detector | Data | Finding |
|---|---|---|---|
| Beluga whale calls (Cotillard et al. 2024, JASA) [Beluga-DETR] | **DETR** pretrained on COCO, fine-tuned on 8,000 3-s spectrogram images | Whale calls with overlap | Boxes calls **even when they overlap in time or frequency**, with very few false detections. **Using DETR to also classify the call type did not work** for them. The paper says DETR had not been tried before in bioacoustics. |
| Bird calls in dense soundscapes (2026 preprint) [TF-loc] | YOLO11, SAM 3, **RF-DETR** vs a non-learned baseline | Bird soundscapes | Fine-tuned vision detectors beat the non-learned baseline; **RF-DETR Large best on most metrics** (abstract). |
| Singapore birds, YOLO11 (from search snippet, title not confirmed) | YOLO11 | Bird soundscapes | F1 0.82 in-distribution vs **0.59 on another region**: the same region-shift drop we see on test_region. |
| Doñana bird song detector (2025) [Donana] | YOLOv8 finds song segments, then species classifiers | Wetland recordings | **Two stages, "detect then name"**, is the pattern to copy. |
| Nocturnal flight calls (2024) [NFC-FRCNN] | Faster R-CNN + FPN | 13,359 boxes, 117 species | The authors say **box annotation is the bottleneck**. |
| Whale SED, DCASE 2026 workshop [DCASE26] | YOLOv11 and RT-DETR vs BEATs | BioDCASE 2026 Task 2 | Image detectors are now a standard baseline for audio events. |
| **BatDetect2** (Mac Aodha et al. 2022) [BatDetect2] | 2-D CNN with self-attention that outputs **call position in time and frequency** plus species | Ultrasonic bat recordings, 17 UK species | mAP 0.88 vs 0.71 for hand-crafted call parameters. A ready-made detector, but for full-band ultrasonic audio (see section 4). |
| **SEDT** (Ye et al. 2021) [SEDT] | DETR on spectrograms, **time-only**: each event = class + centre + duration, Hungarian matching | URBAN-SED, DCASE 2019 T4 | Removes thresholding and median-filter post-processing. Closest "pure DETR for audio events" design. |
| **YOHO** (Venkatesh et al. 2022) [YOHO] | YOLO-style regression of start/end per class, all convolutional | Several SED sets | +1–6% relative F vs CRNN, ≥ 6× faster. |

**What carries over to us:**

1. **Our labels are detection labels.**

   | Labels in boxes.csv | Boxes with time **and** frequency bounds | Median box length |
   |---|---|---|
   | **Birds, train** | **15,026, all with frequency bounds** | 0.87 s |
   | Birds, val / test / test_region | 1,720 / 1,507 / 628, all with frequency bounds | |
   | Frogs, train | 10,300, only **40%** with frequency bounds | 0.04 s (single pulses) |
   | Frogs, test | 3,540, only **2%** with frequency bounds | |

   A box detector is feasible **for birds**. Frogs would need a time-only detector (SEDT/YOHO style).
2. **Copy the beluga lesson: detect, then classify.** Train the detector class-agnostic ("is there a call here?"). Then crop or mask each box and let frozen Perch plus our fusion name the species. This keeps Perch's species knowledge, which a detector trained from 15k boxes would not have.
3. **Nested boxes must be fixed first.** Doc 15 found that most same-species "overlaps" are bout boxes around call boxes (`nested_in_same_class`). A detector trained on both learns two conflicting box sizes. Drop the outer bout boxes, or train two box types.
4. **Compute.** DETR-family models are slow to train (the Frontiers 2025 review notes high data and inference cost [Frontiers-review]). On our CPU-only Intel Mac, a YOLO-nano class-agnostic pilot is the realistic first step. RF-DETR / DETR would need a GPU (Colab or the team's).
5. **The metric changes.** Matching by box IoU (or IoMin) gives call-level precision and recall, not window cmAP. That is the "clean call-level evaluation" meeting point 3 asked for.

## 3. Front ends and pre-processing

| Idea | Paper | Can we use it with frozen Perch? |
|---|---|---|
| **PCEN** instead of log-mel: adaptive gain control that suppresses steady noise (insects, cars) and keeps short chirps | Lostanlen et al. 2019 (PLoS ONE; IEEE SPL) [PCEN] | **No** for Perch: its front end is fixed. **Yes** for any new model we train (the detector in section 2, a bat/insect model). It is also known to reduce dawn-vs-dusk overfitting, which is relevant to region shift. |
| **MixIT separation**, then classify each separated channel and take the **max over channels + original** | Denton, Wisdom, Hershey 2022 (ICASSP) [MixIT] | **Yes, in principle.** It sits before frozen Perch, and it improved bird classification precision on three datasets. Costs: the bird separation model is a TensorFlow release (we cannot run TF ≥ 2.17 on Intel macOS; it would need ONNX conversion or another machine), and it is about 4–8× Perch inference per window. It is the most direct borrowable fix for **overlapping calls without new labels**. |
| **Wavegram / two-channel input** | PANNs [PANNs] | Only for a new model. |

## 4. FFT / audio-signature inputs and the bats (meeting point 6)

Checked in our labels:

| Bat label | Boxes in train / test | Frequency band of boxes (median f_low → f_high) |
|---|---|---|
| *Taphozous melanopogon* | 0 / 27 | 11.8 kHz → **16.0 kHz** |
| *Tadarida aegyptiaca* | 0 / 16 | 14.0 kHz → **16.0 kHz** |
| *Pteropus medius* (fruit bat) | 5 / 0 | — |
| Chiroptera (order only) | 2 / 2 | 6.5 → 9.3 kHz |

- The data is sampled at **32 kHz, so nothing above 16 kHz exists in the files**. The bat boxes run up to exactly 16 kHz, which means annotators boxed the audible bottom edge of calls that continue higher. Perch's mel range also stops at 16 kHz.
- **Both test bat species have zero training boxes and no Perch class.** No input representation (FFT, linear spectrogram, wavelet) can learn a species it has never seen labelled.
- BatDetect2-style tools work on full-band ultrasonic recordings, so they do not transfer to these files.
- **Conclusion for point 6:** an FFT/linear-frequency branch could help the **12–16 kHz band** that mel bins compress (insects, some frogs). It cannot fix the bats. Fixing the bats needs labelled bat training data, ideally from an ultrasonic recorder. That is a data request to the team, not a modelling task.

## 5. Context across windows and few-shot learning

| Idea | Source | Fit |
|---|---|---|
| **Sequence model over all windows of a recording**: ProtoSSM, a Mamba/state-space model reading Perch embeddings of consecutive 5 s windows. Another team simply smoothed predictions with a 7-tap kernel. | BirdCLEF+ 2026 working notes [BirdCLEF26-340, -335] | **Best fit for meeting point 5.** It uses our cached Perch embeddings, needs no audio re-processing, and runs on CPU. Docs 16/17 showed that *within-window* context adds little; *across-window* context (the same species keeps calling) is untested here. **Start with the smoothing kernel**: no learning, a 1-hour test. |
| BirdCLEF SED heads (attention pooling over frames) + **pseudo-labelling / noisy-student** | BirdCLEF+ 2026 notes [BirdCLEF26] | Pseudo-labelling unlabelled soundscapes was "the main lever" there. For us it would mean labelling more train audio with the current system. This bends the "never augment val/test" rule only if applied to train audio alone, so it would need a team decision. |
| **Prototypical networks** (few-shot, 5 examples per class) | DCASE Task 5, 2021–2024 [DCASE-T5] | 49 of 83 test species appear in only one recording (doc 15). A prototype classifier on Perch embeddings (mean embedding per species + distance) is a cheap alternative to logistic regression for rare species. |

## 6. Recommendation: what to borrow, in order

| # | Borrow | Meeting point | Cost on our machine | First test (rule to be pre-registered, as before) |
|---|---|---|---|---|
| 1 | **Temporal context**: kernel smoothing, then a small GRU/transformer over consecutive Perch embeddings | 5 | Low (CPU, cached embeddings) | cmAP and F1 vs LF-1 + cal on test and test_region |
| 2 | **Detect-then-name**: class-agnostic YOLO-nano on bird spectrograms (outer bout boxes removed), Perch + LF-1 names each box | 3 | Medium (CPU pilot; GPU for DETR) | Call-level box recall/precision at IoU 0.5 on test birds; same-species overlap cases |
| 3 | **Prototype classifier** for species with few recordings | 2 / rare species | Low | AP on species with ≤ 1 train recording |
| 4 | **MixIT separation before Perch** (max over channels) | 3 | High (TF model conversion, slower inference) | cmAP on windows with overlap_type ≠ none |
| 5 | DETR / RF-DETR proper, fine-tuned AST/BEATs | 3 / 7 | Needs GPU | Only if 2 works and a GPU is available |
| — | FFT branch for bats | 6 | — | **Not recommended:** the data stops at 16 kHz and the test bats have no train labels |

## Sources

- [Perch 2.0] van Merriënboer et al., *Perch 2.0: The Bittern Lesson for Bioacoustics*, arXiv 2508.04665 — https://arxiv.org/pdf/2508.04665
- [Perch-whale] Burns et al., *Perch 2.0 transfers 'whale' to underwater tasks*, arXiv 2512.03219 — https://arxiv.org/abs/2512.03219
- [PANNs] Kong et al., arXiv 1912.10211 — https://arxiv.org/pdf/1912.10211
- [AST] Gong, Chung, Glass, arXiv 2104.01778 — https://arxiv.org/pdf/2104.01778
- [PaSST] Koutini et al., arXiv 2110.05069 — https://ar5iv.labs.arxiv.org/html/2110.05069
- [HTS-AT] Chen et al., arXiv 2202.00874 — https://arxiv.org/abs/2202.00874
- [BEATs] Chen et al., ICML 2023, arXiv 2212.09058 — https://arxiv.org/pdf/2212.09058
- [BirdSet] Rauch et al., arXiv 2403.10380 — https://arxiv.org/abs/2403.10380v4
- [AudioProtoPNet] Heinrich, Sick, Scholz, arXiv 2404.10420 — https://arxiv.org/pdf/2404.10420
- [Beluga-DETR] Cotillard et al. 2024, JASA 156(6):3723 — https://pubs.aip.org/asa/jasa/article/156/6/3723/3324024/Automatic-detection-and-classification-of-beluga
- [TF-loc] *Time-frequency localization of bird calls in dense soundscapes*, arXiv 2606.10407 — https://arxiv.org/html/2606.10407
- [Donana] *A Bird Song Detector … Doñana*, arXiv 2503.15576 — https://arxiv.org/pdf/2503.15576
- [NFC-FRCNN] arXiv 2412.03633 — https://arxiv.org/pdf/2412.03633v2
- [DCASE26] DCASE 2026 workshop proceedings — https://dcase.community/workshop2026/proceedings
- [Frontiers-review] Frontiers in Marine Science 2025 — https://www.frontiersin.org/journals/marine-science/articles/10.3389/fmars.2025.1567001/full
- [BatDetect2] Mac Aodha et al., bioRxiv 2022.12.14.520490 — https://www.biorxiv.org/content/10.1101/2022.12.14.520490v1 ; code https://pypi.org/project/batdetect2/
- [SEDT] Ye et al., arXiv 2110.02011 — https://arxiv.org/abs/2110.02011 ; SP-SEDT arXiv 2111.15222
- [YOHO] Venkatesh, Moffat, Miranda, Applied Sciences 12(7):3293 — https://arxiv.org/abs/2109.00962v2
- [PCEN] Lostanlen et al., *Robust sound event detection in bioacoustic sensor networks*, PLoS ONE 2019 — https://arxiv.org/pdf/1905.08352v2.pdf
- [MixIT] Denton, Wisdom, Hershey, ICASSP 2022 — https://research.google/pubs/improving-bird-classification-with-unsupervised-sound-separation/
- [BirdCLEF26] BirdCLEF+ 2026 working notes — https://ceur-ws.org/Vol-4283/paper340.pdf , https://ceur-ws.org/Vol-4283/paper335.pdf , https://arxiv.org/pdf/2607.14474
- [DCASE-T5] DCASE few-shot bioacoustic event detection reports — https://dcase.community/documents/challenge2021/technical_reports/DCASE2021_Tang_54_task5.pdf
- Frog CNN examples: AnuraSet (Scientific Data 2023) — https://www.nature.com/articles/s41597-023-02666-2.pdf
