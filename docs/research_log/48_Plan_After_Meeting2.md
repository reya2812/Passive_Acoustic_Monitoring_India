# 48 — Full plan for everything discussed in the supervisor meeting (written before any of it is run)

Written 2026-11-27, after the supervisor meeting on the two-branch architecture (minutes in memory; rating 7–8/10).

Every experiment below has its decision rule fixed here, before results. The fixed parts stay as before:
- splits, the Perch ONNX and the stored audio;
- val/test are never augmented;
- each new branch is compared with the same-refit control (NONE) and with LF-1;
- bootstrap over recordings (500, seed 1404);
- every scoring job runs the coverage audit (`b61`);
- nothing is pushed to the team repo;
- heavy runs go on the HPC (at most 1 GPU job and 2 running jobs at a time).

---

## The meeting's action items → work packages

| # | Supervisor asked for | Work package |
|---|---|---|
| 1 | One table showing the whole journey: Perch → our fusion → call branch → ensembles → BirdNET → human best case | **WP1** comparison table |
| 2 | Aggregate at the logit level; compare a simple (non-trainable) ensemble with a learnable one; handle a variable number of calls | **WP2** aggregation study (feeds WP1) |
| 3 | Explain why detector + BirdNET beats both alone, before claiming it | **WP3** BirdNET check |
| 4 | Try DETR for call detection, fine-tuned on spectrograms with the existing annotations | **WP4** DETR detector |
| 5 | Look for detection models built for environmental (non-speech) sounds | **WP5** zero-shot sound-event detector |
| 6 | Specialist models for frogs and mammals, like BirdNET for birds | **WP6** specialist search |
| 7 | Keep a strong working fallback even if the detector never works | Built into WP1 (LF-1 + BirdNET row) |
| 8 | Final presentation showing the full experimental journey | **WP8** final deck |
| — | (our own) How good must a detector be? | **WP7** degraded-oracle curve |

---

## WP1 — The full comparison table (the slide the supervisor asked for)

**Rows**:

| # | System | Notes |
|---|---|---|
| 1 | Standalone Perch, raw | per-species thresholds on val, as doc 08 |
| 2 | Perch + the same calibration as ours | answers "is it just calibration?" |
| 3 | Head A alone | |
| 4 | **LF-1 = left branch** (Perch + Head A, learned fusion) | current system |
| 5 | **Right branch only** | per-call Perch scores (max over calls; whole-clip Perch where no call is found) |
| 6 | Two branches, **simple ensemble** (non-trainable) | WP2 |
| 7 | Two branches, **learnable ensemble** | the b47 fit |
| 8 | Row 7 + BirdNET | |
| 9 | LF-1 + BirdNET (no call branch) | **the fallback if the detector never works** |

**Rows 5–8 are run twice:**
- with **human-marked call timing** (the best case);
- with the **best automatic detector** (WP4/WP5 winner, otherwise the time-only CRNN).

**Columns** (test and Jharkhand):
- macro AP over all species;
- macro AP on the 341 species Perch knows;
- birds / frogs / mammals macro AP;
- precision, recall and F1 at one calibrated threshold (p ≥ 0.3, hierarchical Platt on val, as doc 11);
- false alarms on clips with no labels;
- co-occurring-species recall (CSR).

Each row also gets its difference from the row it builds on, with a 95% CI.

**Correction carried into the table:** standalone Perch is **0.581** on test (0.515 on val; 0.418 on Jharkhand), not "0.52". Fusion's gain over Perch is in **precision / F1 / false alarms / frogs**, not in overall ranking. The table will show both.

**Cost:** CPU only, from saved scores; a calibration step is added for each row. About 2–3 hours.

**No decision rule.** This is reporting: every row is shown whatever its value.

## WP2 — Aggregation: simple vs learnable, and the variable number of calls

**The supervisor's concern:** a clip can have 0 to 10 calls, so the call branch doesn't give a fixed-size input.

**Our answer, made explicit:** pool over calls **per species at the logit level**. This gives one fixed vector over all species, however many calls there are:
- Bmax = the maximum over calls of the per-call logit;
- Bmean = the mean over calls;
- with no call, Bmax = Bmean = the whole-clip logit.

**Variants compared** (all on the same saved per-call scores):

| Variant | Trainable? | Rule |
|---|---|---|
| S1 | no | average of z-scored logits: (z(P) + z(H) + z(Bmax)) / 3, z-scores per species on train_fit |
| S2 | no | max of z-scored logits (P, H, Bmax) |
| S3 | no | S1 + z(BirdNET) for mapped bird species |
| L1 | yes | current b47: per-species `a·P + c·H + d·Bmax + e·Bmean + b` |
| L2 | yes | the supervisor's fixed-slot idea: L1 plus the 2nd and 3rd largest call logits, and the number of calls (zero-filled when fewer calls exist) |
| L3 | yes | L1 + BirdNET (= row 8) |

**Rule (test cmAP, learnable minus simple, same inputs):**
- **LEARNABLE NEEDED**: L1 − best of S1/S2 ≥ +0.01 with CI lower bound > 0.
- **SIMPLE IS ENOUGH**: CI includes 0.
- L2 counts as better than L1 only if L2 − L1 ≥ +0.01 with CI lower bound > 0.

**Cost:** CPU. L2 needs the 2nd and 3rd call logits, so per-call scores must be re-saved. That means one GPU re-score of the human-timing and CRNN boxes (about 30 min).

## WP3 — Detector + BirdNET: why is it more than the sum?

**Seen so far:**
- detector alone −0.005, BirdNET alone +0.007, together +0.019;
- grid alone +0.001, grid + BirdNET +0.031.

**Checks, in order:**
1. **Same λ for every candidate** (λ fixed at 0.1) to remove pick-by-pick differences.
2. **BirdNET only on the 269 mapped bird species.** For all other species the BirdNET feature is currently a copy of P, which can change how the weights shrink. Remove it.
3. **Where the gain sits:** per-species differences (combined minus each alone), taxon by taxon, and the top 10 species driving it.
4. **A shuffled control:** permute BirdNET scores across windows *within each species*. If the combined gain survives shuffling, it's a fitting artefact, not information.
5. **Contamination check:** do any of our recordings come from public archives BirdNET was trained on (Xeno-canto / Macaulay)? Check the dataset's `source` / `contributor` columns. If yes, report the BirdNET result with and without those recordings.

**Rules:**
- **REAL INTERACTION**: after checks 1–2, combined − best single ≥ +0.01 with CI lower bound > 0, **and** the shuffled control gives ≤ +0.005.
- **ARTEFACT**: the shuffled control keeps ≥ half the combined gain.
- **CONTAMINATED**: the BirdNET gain on uncontaminated recordings is < half the overall gain.

**Cost:** CPU, about 1–2 hours.

## WP4 — DETR call detector (the supervisor's suggestion)

**Two DETR versions:**
1. **RT-DETR** (Ultralytics `rtdetr-l`, pretrained on COCO, fine-tuned). It's a DETR-family model that drops into our existing YOLO pipeline and data.
2. **DETR** (Hugging Face `facebook/detr-resnet-50`, fine-tuned). The original architecture the supervisor named. Run only if RT-DETR trains cleanly; it is slower to converge.

**Common settings:**
- Data: the detector v2 spectrograms (1024 × 512, denoised) with the existing call annotations as ground truth.
- All call types (birds, frogs, mammals), class-agnostic. YOLO used birds only.
- Two copies as before:
  - "a" trained on the detector half of train, for honest `train_fit` boxes;
  - "b" trained on all of train, for val / test / Jharkhand.
- Fine-tuned, not trained from scratch.

**Generalisation measures (pre-set; the same for RT-DETR and the YOLO re-run):**
- training augmentation: random gain, mixing in another training recording's background at −10 to 0 dB, small time shifts;
- model and threshold chosen on **recording-balanced** val recall.

**Window length:** the supervisor mentioned 5 / 10 / 15 s windows. Main run on our 5 s grid (the labels are per 5 s). A 10 s-context variant (predict on the centre 5 s) runs only if 5 s passes the gate.

**Detector gate (as doc 35):** val recording-mean recall @ IoU 0.3 ≥ 0.50 → PROCEED; test and Jharkhand are reported.

**Use:** the call branch takes the detected **timing** (doc 41: timing is enough) and goes through the WP2 L1 fit.

**Decision (doc 36 sizes, test cmAP minus NONE):**
- **ADOPT**: ≥ +0.02 with CI lower bound > 0, and Jharkhand ≥ −0.01.
- **PARTIAL**: CI lower bound > 0.
- **NOT YET**: otherwise.

**Cost:** GPU, about 1–2 hours for RT-DETR a + b, plus about 2–3 hours for DETR. Queued one at a time.

## WP5 — A detector built for environmental sounds (zero-shot)

**Candidate: PANNs CNN14 in sound-event-detection mode.**
- It is trained on AudioSet (environmental sounds, not speech) and outputs a score **every 10 ms** for classes like *Bird, Bird vocalization, Frog, Insect, Animal*.
- That makes it a ready-made, never-trained-on-our-data time detector. Because it isn't fitted to our recordings, it may carry over to new ones better than our detectors did.

**Setup:**
- Call score per frame = max of the animal-sound classes.
- Intervals are built exactly as for the CRNN (doc 42), with the threshold picked on val.
- Gate, use and decision: as WP4.

**Fallback candidate if PANNs isn't available:** YAMNet frame scores (0.48 s hop; coarser).

**Cost:** GPU or CPU, about 1 hour.

## WP6 — Specialist models for frogs and mammals

**Step 1 — search** (literature and model hubs, about 2 hours): look for pretrained models covering frogs or mammals in South Asia.

**Rule to test a model:** it must cover **≥ 3 of our test species** in that group by scientific name, run offline, and have a licence allowing research use.

**If one qualifies:** add it like BirdNET (whole clip, one more learned-weight feature for the mapped species), and judge it with the BirdNET rule:
- test cmAP for that group ≥ +0.01 with CI lower bound > 0;
- Jharkhand ≥ −0.01.

**If none qualifies:** report the search and its result as the outcome ("no suitable frog/mammal model exists for these species"). That is a legitimate result.

## WP7 — How good must a detector be? (degraded-oracle curve)

**Setup:**
- Start from the human timing boxes (best case +0.063).
- Keep a random 70 / 50 / 30% of them, **and/or** add false intervals at 0 / 0.5 / 1 per window, taken from the CRNN's own false alarms so they look realistic.
- Each version is re-scored and goes through the same L1 fit.

**Output:**
- the test gain as a function of recall and false-alarm rate;
- which hurts more, misses or false alarms;
- the minimum detector quality that keeps half the gain.

**Use:** if even 70% recall with 0.5 false alarms per window keeps less than half the gain, more detector work is unlikely to pay off. The project then leans on the fallback (row 9) and the call-hint idea.

**Cost:** GPU re-scoring (about 1 hour) plus CPU fits.

## WP8 — Final presentation: the whole journey

**Order:**
1. Problem.
2. Standalone Perch.
3. Our fusion and calibration (ranking about level; precision / F1 / false alarms clearly better; frogs).
4. Why calls matter: the overlap drop.
5. Human-marked best case.
6. Detectors: YOLO, CRNN, DETR, PANNs.
7. BirdNET.
8. Simple vs learnable ensemble.
9. Final table (WP1).
10. What didn't work and why.
11. Future work.

Same design as the earlier decks. An explainer md goes with it.

---

## Order and timeline (one GPU job, two running jobs at a time)

| Order | Job | Where | About |
|---|---|---|---|
| 1 | WP3 checks 1–4 (BirdNET) + contamination lookup | CPU | 1–2 h |
| 2 | WP1 rows 1–4 and 9 (from saved scores) + calibration step | CPU | 2 h |
| 3 | Re-save per-call scores for L2 (human timing + CRNN) | GPU | 30 min |
| 4 | WP2 all variants → WP1 rows 5–8 | CPU | 1–2 h |
| 5 | WP4 RT-DETR a + b → gate → full system | GPU | 2–3 h |
| 6 | WP5 PANNs zero-shot detector → gate → full system | GPU/CPU | 1–2 h |
| 7 | WP7 degraded-oracle curve | GPU + CPU | 2 h |
| 8 | WP4 DETR (original), if RT-DETR trained cleanly | GPU | 3 h |
| 9 | WP6 specialist search (runs in parallel; reading only) | — | 2 h |
| 10 | Re-run WP1 with the best detector; WP8 deck + explainer | CPU | 2 h |

Total is about 2 days of compute, mostly waiting in the HPC queue. Items 1, 2 and 9 can start right away. Item 3 can run alongside them because it's the only GPU job.

## Files (planned)

- `src/b64_compare_table.py`: WP1 table, calibration and differences.
- `src/b65_simple_ensembles.py`: WP2 S1–S3 and L2.
- `src/b66_birdnet_checks.py`: WP3.
- `src/b67_rtdetr_train.py`, `src/b68_detr_hf.py`: WP4.
- `src/b69_panns_sed.py`: WP5.
- `src/b70_degraded_oracle.py`: WP7.
- Results go under `results/plan48/`.

## Amendment (2026-11-28, before any WP4 training started)

How the WP4 augmentation is implemented. Detectors work on spectrogram images, so audio-level mixing is replaced by its image-level equivalents in Ultralytics:
- **mixup 0.1** blends two training spectrograms (stands in for mixing in another recording's background);
- **hsv_v** brightness jitter stands in for random gain (Ultralytics default);
- **translate** stands in for time shift (default);
- no vertical flip and no hue/saturation jitter, as before.

Label coverage:
- all-taxa labels are written for the **existing** v2 images;
- in the detector half of train, images exist only for windows with ≥ 1 bird box, so frog-only windows there are not in RT-DETR-a's training set;
- RT-DETR-b's extra `train_fit` windows include every window with ≥ 1 call of any taxon.

Gate measure unchanged: val recording-mean **bird** recall @ IoU 0.3 (b51), for comparability with YOLO.

The full system uses the detected **timing** only (frequency limits dropped), via `src/hpc_step3_time.sh`.

**WP5 detail (fixed before running):**
- PANNs "animal-sound classes" = the whole AudioSet *Animal* subtree (class indices 72–136).
- Its scores are not calibrated to our data, so the val threshold grid adds 0.02 / 0.03 / 0.05 / 0.07 below the CRNN's 0.10–0.90.
- Being zero-shot, the same PANNs intervals are honest on `train_fit` as well as val / test / Jharkhand.

**WP6 search result and test (fixed before running, 2026-11-28):**
- **Frogs:** our 7 test frogs are Western Ghats endemics (*Raorchestes* ×5, *Rhacophorus pseudomalabaricus*, *Pseudophilautus wynaadensis*). No available model names them:
  - BirdNET's labels have none of them;
  - AnuraSet covers Neotropical frogs;
  - AudioSet has only a generic "Frog".
  - So no frog specialist is possible. This is reported as the result.
- **Mammals:** AudioSet (PANNs) names 3 of our 7 test mammals:
  - *Canis lupus* ← Dog classes;
  - *Felis catus* ← Cat classes;
  - *Homo sapiens* ← Speech classes.
- That meets the ≥ 3 rule; the AudioSet classes are common names, not scientific names, so they were matched by meaning.
- Tested with the WP6 rule (mammal test cmAP ≥ +0.01 with CI lower bound > 0), via `src/b71_panns_mammals.py`.
