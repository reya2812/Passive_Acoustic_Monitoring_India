# Bat detection: what has been done, what our data supports, and future work

*Written 17 November 2026. The literature was found by web search; most facts come from abstracts, repos or secondary summaries and are marked where uncertain. Facts about our data were checked directly in `data/team_export/tables/` (`boxes.csv`, `recordings.csv`, `splits.csv`).*

## Short answer

- **Bat detection is a mature field built on full-band ultrasonic audio.** Three generations of methods exist:
  - commercial call-parameter software (SonoBat, Kaleidoscope, SonoChiro);
  - random forests on call features (Tadarida, sonotype classifiers);
  - deep learning detectors that box each call in time and frequency (Bat Detective, BatDetect2).

  Bat foundation models are only starting (the USGS NABat model, in development).
- **India has call libraries but no published, peer-reviewed deep learning detector.**
  - Western Ghats libraries cover 15 and 42 species, classified with discriminant analysis.
  - BatEchoMon (2025) is reported in the news only: a CNN covering 6–7 common species.
  - Calls also vary between regions within a species, so foreign classifiers transfer poorly.
- **Our data is better for bats than we thought, but it has no training data.**
  - Both test bat species have **part of their call energy below 16 kHz**, so our 32 kHz copies are not empty. *Tadarida aegyptiaca* calls sit around 14–18 kHz. *Taphozous melanopogon* has its lower harmonic around 13–16 kHz, below the main ~30 kHz one.
  - The full-band 384 / 312.5 kHz originals exist.
  - But every bat recording is in test, and 23 of the 31 ultrasonic recordings have **no boxes at all**.
- **Best future work for us** (details in §6):
  1. A **zero-shot** bat branch: BatDetect2's detector plus a fixed rule from the literature to name the species, scored against the 43 test boxes.
  2. A **downsampling-loss study** on the same recordings at 384 → 32 kHz. Few studies have this kind of matched data, and it tells bird-oriented monitoring projects what they miss.
  3. With new Indian data: fine-tune a detector and classify **call types (sonotypes) with an "unknown bat" option** instead of forcing species.

---

## 1. What our data actually contains (checked)

| | Train | Val | Test | test_region |
|---|---|---|---|---|
| Ultrasonic recordings (originals > 96 kHz) | 0 | 0 | **31** (25 at 384 kHz, 6 at 312.5 kHz; Karnataka 28, Andhra Pradesh 3) | 0 |
| Ultrasonic recordings **with** bat boxes | — | — | **8** | — |
| Ultrasonic recordings with **no boxes at all** | — | — | **23** | — |

| Bat label | Split | Boxes | Recordings | Box length, median (min–max) | Box frequency, median (in 32 kHz copies) |
|---|---|---|---|---|---|
| *Taphozous melanopogon* | test | 27 | 4 | 537 ms (27 ms–12.9 s) | 11.8 → 16.0 kHz |
| *Tadarida aegyptiaca* | test | 16 | 4 | 113 ms (38 ms–12.5 s) | 14.0 → 16.0 kHz |
| Chiroptera (order only) | test | 2 | 1 | 440 ms | 11.5 → 16.0 kHz |
| Chiroptera (order only) | train | 2 | 1 (44.1 kHz) | 662 ms | 1.8 → 2.5 kHz (likely a social / audible call) |
| *Pteropus medius* (fruit bat, audible) | train | 5 | 1 (48 kHz) | 1.2 s | 0 → 16 kHz |

**What this means:**
1. **The labels are at species level.** Two species, 4 recordings each.
2. **The boxes mark call *sequences* (passes), not single pulses.** Echolocation pulses last about 5–20 ms, but the median box is 113–537 ms, and some boxes span 12 s. So any detector must be scored by *pass* (sequence of calls), not by pulse.
3. **We don't know what the 23 box-free ultrasonic recordings contain.** They may hold unlabelled bats (Type A labels are "target species only"), or nothing. They cannot be used as clean negatives until the team says how they were annotated.
4. **Every box stops at exactly 16 kHz.** So it is still open whether annotators used the originals and the export clipped the boxes, or used downsampled audio. This decides whether the boxes can be matched to the originals.
5. **Our system scores bats ≈ 0 for two reasons:**
   - no training positives;
   - no Perch class for either species.

   It is **not** for lack of signal, since part of both species' calls lies below 16 kHz (§3).

## 2. Literature: what has been done

### 2.1 Commercial / call-parameter software
| Work | Method | Finding |
|---|---|---|
| Nebraska study, 2015 (*W. N. Am. Naturalist*) [Lemen2015] | 4 programs (incl. Kaleidoscope Pro, SonoBat) on 29,782 files | **Species-level agreement averaged ~40%** between programs |
| Rydell et al., "a request for prudence" [Rydell] | SonoChiro, Kaleidoscope, BatClassify on Swedish calls | Reliable for broad groups. Species-level performance poor, so validate output manually. |
| Neotropical test (PeerJ preprint) [Neotrop] | Commercial software in the tropics | Questions their reliability outside the regions they were built for |
| Systematic review, 2026 (207 studies) [SysRev2026] | Review | **Machine learning (CNNs, random forests) consistently beat commercial packages** |

**Lesson:** off-the-shelf species IDs do not transfer between regions. Using BatDetect2's UK species model on Indian bats would be wrong; only its *detector* is a candidate.

### 2.2 Feature-based machine learning (random forests, discriminant analysis)
| Work | Method | Finding |
|---|---|---|
| **Tadarida** toolbox, 2017 (*J. Open Research Software*) [Tadarida] | Open-source detect → label → classify; random forest on ~150 call features | Widely used in Europe; extended with local reference calls for Congo cave bats (5 acoustic groups, 82–98% accuracy) [Congo2025] |
| Roemer et al. 2021 [Roemer] | Global sonotype classifier from call shape + peak frequency | **A species can be identified only if its reference calls are in training** |
| López-Baucells et al. 2019, Amazon [LopezB] | Random forest at species / sonotype level | ~85% accuracy needs **≥ 500 pulses per class** |
| SE Asia framework, 2022 [SEAsia] | Supervised ML + confidence threshold for manual checks | Cut manual workload by 86% where species classifiers are not yet feasible |
| **Wordley et al. 2014, southern Western Ghats** [Wordley] | Discriminant analysis, leave-one-out | 15 species. Constant-frequency (CF) callers 100%, frequency-modulated (FM) callers 90%. 5 species described for the first time. |
| **Western Ghats echobank** (Raman, Hughes et al.) [Echobank] | Reference library from 30 sites + literature | 42 echolocating species, 6 described for the first time |
| Western Ghats coverage [NatureIndia] | — | **The same species calls differently in different regions** (e.g., *Rhinolophus rouxii*, *Hipposideros pomona*) |

### 2.3 Deep learning detectors
| Work | Method | Finding |
|---|---|---|
| **Bat Detective**, 2018 (*PLoS Comp Biol*) [BatDetective] | CNN on spectrograms, sliding window, citizen-science labels | First open deep learning bat call detector; faster than real time |
| **BatDetect2**, 2022–26 (bioRxiv) [BatDetect2] | 2-D CNN + temporal self-attention. **Outputs each call's time, frequency and species** | mAP 0.88 vs 0.71 for a call-parameter baseline (UK, 17 spp). Tested on UK, Mexico, Australia and Brazil data. **Detection transfers better than species labels.** Fine-tuning scripts provided. An unofficial ONNX conversion of the UK model exists (CC BY-NC) [BD2-ONNX], which might run on our Intel Mac without PyTorch. |
| CNN on call plots, 2021 [CallPlots] | Transfer learning + augmentation | Large gains even at very small sample sizes |
| Fine-tuning a full-spectrum bat CNN for a new site (from search summary; exact paper not confirmed) | Fine-tuning | Noise, species mix and recorder hurt accuracy; 600–900 annotated recordings raised it by up to 31% |
| **Individual identification**, 2026 preprint [Individual] | Deep learning, greater leaf-nosed bat | Up to 91% individual ID (lab conditions) |
| Edge: Bat2Web, 2024 (*Sensors*) [Bat2Web]; Cortex-M4 CNN thesis, 2024 [M4]; AudioMoth algorithms, 2019 [AudioMoth] | On-device detection / classification | Microcontroller detector AP ~0.60–0.70. Jetson / Coral classifiers F1 0.96 on the authors' own data. |

### 2.4 Foundation models and embeddings
| Work | Finding |
|---|---|
| USGS **NABat foundation model** [NABat] | Self-supervised (MoCo) spectrogram model for North American bats; in development, shared on request |
| SSL encoders on bat song syllables (2024) [BatSSL] | **Speech-pretrained** encoders gave the most distinct bat syllable embeddings |
| Bioacoustic foundation model review (2025) [FMReview] | Bird models (BirdMAE, Perch) lead on bird benchmarks; no strong ultrasonic model is reported |

Perch 2.0 has no bat training data, and its input stops at 16 kHz.

### 2.5 Libraries, datasets, tools
- **ChiroVox** [ChiroVox]: about 3,900 reference recordings of about 190 species worldwide (CC licences, non-commercial). It is a call library, not a detection benchmark.
- **ChirosetEurope** (2026): a curated European metadata set.
- **Whombat** [Whombat] (*Methods Ecol Evol* 2025): an open annotation tool from the BatDetect2 group. It supports model-assisted annotation, the loop we would use to label bat passes.

### 2.6 India-specific
- The libraries in §2.2 (Western Ghats; also Gujarat call descriptions [Gujarat]).
- **BatEchoMon** (2025, news reports, not peer-reviewed) [BatEchoMon]: a CNN separates bat calls from other sounds and classifies by peak frequency and call structure; covers only 6–7 common Indian species.
- A student CNN-vs-random-forest project from Bengaluru [RVCE] (not peer-reviewed).
- **No peer-reviewed deep learning bat detector evaluated on Indian data was found.**

### 2.7 Bats in low-sample-rate (bird-oriented) recordings
- A 2024 study (*Biodiversity and Conservation*) [Mobile48k] compared phones (44.1–48 kHz) with bat detectors. **Within 8–24 kHz, phones recorded almost the same species and call counts.** Low-frequency echolocation and social calls are usable; high-frequency bats are lost.
- Social calls can be assigned to species using the surrounding echolocation pulses [Mobile48k].

## 3. Our two test species (published call traits)

| Species | Call type | Peak frequency | Below 16 kHz? | Source |
|---|---|---|---|---|
| *Tadarida aegyptiaca* (Egyptian free-tailed bat) | Long (10–20 ms), narrowband (5–10 kHz) search calls | **~14–18 kHz** (up to ~26 kHz; one handbook gives ~23 kHz) | **Partly** (lower part of the call) | [TadAeg] |
| *Taphozous melanopogon* (black-bearded tomb bat) | Low-intensity FM calls, up to 4 harmonics, **most energy in the 2nd harmonic** | **~30 kHz** (India: 25.8–32.5 kHz Andamans; 26–28 kHz Madurai; China/Thailand/Myanmar ~30 kHz) | **Lower harmonic only** (~13–16 kHz) | [TapMel], [Gujarat], [HKBat] |

**Consequences:**
- **In the full-band originals the two species should separate on peak frequency alone**: about 18 kHz vs about 30 kHz. A fixed rule from published values could name them **without training**, which keeps the test set honest.
- **In our 32 kHz copies:**
  - only *Tadarida*'s main band is partly visible;
  - *Taphozous* shows just its weaker lower harmonic.

  That matches the boxes (f_low 14.0 vs 11.8 kHz). A low-frequency bat detector on the copies is possible in principle, but weaker.
- **Caveat:** these values are from secondary summaries and other regions, and calls vary by region (§2.2). Check the source papers before fixing a rule.

## 4. Gaps in the literature that our setting fits

1. **Region transfer to India is untested.** No one has reported BatDetect2 (or any deep learning detector) on Indian recordings.
2. **Paired full-band and downsampled audio of the same events is rare.** We have both, so we can measure how much bat detection a 32 kHz, bird-oriented deployment loses, and for which species.
3. **Few systems combine audible and ultrasonic species from the same deployment.** Bird and bat pipelines are usually separate projects.
4. **Tropical assemblages need open-set sonotype methods.** Everyone notes that unknown species get forced into known classes [Roemer], but no work found adds an "unknown bat" output.

## 5. Constraints that shape what we can honestly do

- **The test set must stay a test set.** All bat recordings are test, so no bat model may be trained or tuned on them under the frozen splits. Anything we run there must be zero-shot, with its rule written down before running.
- **8 recordings and 2 species are a feasibility demo, not a species-ID result.** A real result needs new Indian training data.
- **Missing labels.** Box-free ultrasonic recordings and target-species-only labels mean we can measure **recall**, but precision only after the team confirms what was labelled.
- **Compute.** BatDetect2 needs PyTorch (our Intel Mac has torch 2.2.2; whether they're compatible is unknown). The unofficial ONNX export may avoid this (licence: non-commercial, fine for coursework).

## 6. Future work, ranked

| # | Work | Needs | Output | Honest framing |
|---|---|---|---|---|
| **F1** | **Zero-shot bat detection on the originals.** Run BatDetect2's detector only (ignore its UK species), merge pulses into passes, and score pass-level recall against the 43 boxes. | The 31 originals; box mapping confirmed | Recall per species; detections on the 23 box-free recordings (for the team to review) | "Does a UK-trained detector find Indian bat passes?" A transfer test (gap 1). |
| **F2** | **Fixed species rule from the literature.** Peak frequency of detected pulses: ~18 kHz → *Tadarida*, ~30 kHz → *Taphozous*. Thresholds written before running. | F1; checked literature values | Species accuracy on detected passes | Zero-shot, knowledge-based. Small, but honest. |
| **F3** | **Downsampling-loss study.** Re-run F1 on the same originals resampled to 192 / 96 / 48 / 32 kHz; also Perch embeddings on the 32 kHz copies. | F1 | Detection recall vs sample rate, per species | Gap 2: "what does a bird-oriented recorder miss?" Cheap, and new for Indian species. |
| **F4** | **Bat branch inside our system.** Recordings with originals > 96 kHz are routed to F1+F2, which write per-window scores into the existing bat columns; then re-run cmAP. | F1, F2 | Test cmAP / mammal AP with vs without the branch | Pass mark set before running, as in docs 16–19. Upper bound about +0.02 cmAP (2 of 83 species). |
| **F5** | **Embedding probe** (exploratory). Perch on 32 kHz, BatDetect2 features and a speech-SSL encoder on the originals; linear probe for the 2 species with leave-one-recording-out. | Originals | Which representation separates the species | Reported as exploratory only (it uses test recordings). |
| **F6** | **Annotate with model help.** Label the 23 box-free recordings in Whombat, starting from F1's suggestions; add negatives. | Team time | A bat call/pass set with known completeness | Fixes the precision problem. Must be agreed as a **separate bat split**, not taken from test. |
| **F7** | **Train for India** (needs new data). Fine-tune BatDetect2 or train a frequency-aware detector. Classify **sonotypes** with an "unknown bat" option; species only where reference calls exist (Western Ghats echobank, ChiroVox). | New Indian ultrasonic recordings with IDs from several sites | A trained Indian bat detector/classifier | Gaps 1 and 4. The real research contribution, if the data comes. |
| **F8** | **A unified system.** Audible branch (Perch + LF-1 + calibration) and ultrasonic branch output one window × species table per site. | F4 / F7 | Combined biodiversity report | The framing for the final report. |

**Recommended order:**
1. Ask the team for the inputs (§7).
2. Run F1 and F3 as soon as the originals arrive (no training, so the test set stays usable).
3. Then F2 and F4 with rules written down before running.
4. F5 is optional.
5. F6–F7 depend on the team and new data.

## 7. What to request from the team

1. The **31 original full-band files** (sample rate, bit depth and channels confirmed).
2. **How the bat boxes were drawn:** on the originals or on downsampled audio? Why do they stop at 16 kHz?
3. **What the 23 box-free ultrasonic recordings contain:** unannotated, or checked and empty?
4. **Whether bat annotations are complete** for the 8 labelled recordings (every pass, or a sample).
5. **Any other Indian ultrasonic recordings with species IDs**, ideally from other sites and nights, for a separate bat train/val split.
6. Agreement that a **separate bat split** may be created without touching the frozen audible splits.

## Sources

- [BatDetect2] Mac Aodha et al., *Towards a General Approach for Bat Echolocation Detection and Classification*, bioRxiv 2022.12.14.520490 — https://www.biorxiv.org/content/10.1101/2022.12.14.520490v2 ; package https://pypi.org/project/batdetect2/ ; fine-tuning readme https://huggingface.co/spaces/macaodha/batdetect2/blob/main/bat_detect/finetune/readme.md
- [BD2-ONNX] Unofficial ONNX conversion (CC BY-NC 4.0) — https://huggingface.co/legojoey17/batdetect2-uk-same-onnx
- [BatDetective] Mac Aodha et al. 2018, PLoS Comp Biol — https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5843167/
- [CallPlots] *Automated classification of bat echolocation call recordings with artificial intelligence* — https://www.sciencedirect.com/science/article/abs/pii/S1574954121003174
- [Individual] Individual signatures in greater leaf-nosed bat calls, bioRxiv 2026 — https://www.biorxiv.org/content/10.64898/2026.03.31.715443v1.full
- [SysRev2026] Systematic review of bat echolocation analysis methods — https://link.springer.com/article/10.1007/s44353-026-00087-x
- [SensingRev] Structured review of bat sensing — https://arxiv.org/pdf/2512.07153
- [Tadarida] Tadarida toolbox, J. Open Research Software 2017 — https://refworks.reference-global.com/article/10.5334/jors.154
- [Congo2025] Cave-dwelling bats with a sonotype classifier — https://bioacoustics.info/article/passive-acoustic-monitoring-cave-dwelling-bats-sonotype-classifier
- [Roemer] Roemer et al. 2021, automatic classifier of bat sonotypes around the world — https://pontlevis.institut-langevin.espci.fr/biblio/2023/9/4/2045/files/Roemer%20et%20al.%20-%202021%20-%20An%20automatic%20classifier%20of%20bat%20sonotypes%20around%20the%20world.pdf
- [LopezB] López-Baucells et al. 2019, Ecological Informatics — https://ppbio.inpa.gov.br/sites/default/files/Lopez_Baucells_A_et_al_2019_Ecological_Informatics.pdf
- [SEAsia] ML framework for Southeast Asian echolocation calls — https://scholar.lib.ntnu.edu.tw/zh/publications/a-machine-learning-framework-to-classify-southeast-asian-echoloca/
- [Lemen2015] Low agreement among automated identification programs — https://bioone.org/journals/western-north-american-naturalist/volume-75/issue-2/064.075.0210/The-Problem-of-Low-Agreement-among-Automated-Identification-Programs-for/10.3398/064.075.0210.full
- [Rydell] Testing automated identification: a request for prudence — https://research-information.bris.ac.uk/en/publications/testing-the-performances-of-automated-identification-of-bat-echol/
- [Neotrop] Automated software reliability in the Neotropics — https://peerj.com/preprints/26712v1
- [Wordley] Wordley et al. 2014, Acoustic identification of bats in the southern Western Ghats — https://bioone.org/journals/acta-chiropterologica/volume-16/issue-1/150811014X683408/Acoustic-Identification-of-Bats-in-the-Southern-Western-Ghats-India/10.3161/150811014X683408.full
- [Echobank] Echobank for the bats of the Western Ghats — https://www.semanticscholar.org/paper/Echobank-for-the-Bats-of-Western-Ghats-Biodiversity-Raman-Hughes/11f4800c096be6e10c9313da256a4814c8943761
- [NatureIndia] The inaudible identities of Western Ghat bats — https://www.nature.com/articles/nindia.2014.142
- [Gujarat] Echolocation calls of some bats of Gujarat, India — https://www.researchgate.net/publication/339180093_Echolocation_calls_of_some_bats_of_Gujarat_India
- [TapMel] Wei et al. 2008, *T. melanopogon* from SW China — https://bioone.org/journals/acta-chiropterologica/volume-10/issue-1/150811008X331081/Wing-morphology-echolocation-calls-diet-and-emergence-time-of-black/10.3161/150811008X331081.full
- [HKBat] Hong Kong Bat Radar, *T. melanopogon* — https://hkbatradar.com/en/taphozous_melanopogon/
- [TadAeg] *Tadarida aegyptiaca* — https://animaldiversity.org/accounts/Tadarida_aegyptiaca ; https://treatment.plazi.org/id/194287C9FF92BA3EB486FDFBBAF7F96C
- [NABat] USGS bat acoustics foundation model — https://www.usgs.gov/centers/fort-collins-science-center/training-open-source-foundation-model-bat-acoustics-using-data
- [BatSSL] Bat song syllable representations in SSL encoders — https://arxiv.deeppaper.ai/papers/2409.12634v1?locale=en
- [FMReview] Foundation models for bioacoustics, a comparative review — https://arxiv.deeppaper.ai/papers/2508.01277v1
- [ChiroVox] ChiroVox: a public library of bat calls, PeerJ 2022 — https://peerj.com/articles/12445
- [Whombat] Whombat annotation tool — https://arxiv.org/abs/2308.12688 ; https://github.com/vogelbam/whombat
- [BatEchoMon] Mongabay India, Apr 2025 — https://india.mongabay.com/2025/04/automating-bat-detection-for-more-efficient-monitoring-and-data-collection/
- [RVCE] CNN bat call detection project — https://www.ijrti.org/papers/IJRTI2406040.pdf
- [Mobile48k] Using mobile device built-in microphones to monitor bats — https://link.springer.com/article/10.1007/s10531-024-02818-9
- [Bat2Web] Bat2Web, Sensors 2024 — https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11086295/
- [M4] Cortex-M4 bat detector thesis — https://thesis.dial.uclouvain.be/entities/masterthesis/f8b8e136-a5dc-46db-a4a9-675aca465486
- [AudioMoth] AudioMoth detection algorithms, Sensors 2019 — https://eprints.soton.ac.uk/428582/1/sensors_19_00553.pdf
