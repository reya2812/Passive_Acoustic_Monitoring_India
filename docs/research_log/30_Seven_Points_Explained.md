# The 7 meeting points: what we did, what we got, what we inferred

*21 November 2026. A companion to the deck `PAM_India_7Points_Deck.html` (11 slides). For each supervisor point it explains, in plain words, what we did, the results, and what we concluded. The last section explains the proposal slide (splitting the audio at the calls). Full detail is in docs 15–29; doc 26 is the formal report.*

---

## Background you need for every point

**The task.**
- Field recordings from India (IEN Type A) are cut into 5-second windows.
- For each window, the system says which of 362 species (birds, frogs, mammals) are calling.
- A window can contain several species, or none.

**The system before the meeting.**
- **Perch 2.0:** Google's bird-sound model, kept frozen. We never retrain it.
- **Head A:** our own small classifier on top of Perch's internal features.
- Their scores were mixed with weights searched on val, then a threshold decided "present or not".

**Two test sets.**
- **test:** new recordings from the same regions as training.
- **test_region:** all of Jharkhand, a state never seen in training. Birds only. It checks whether the system works in a new place.

**How we worked.**
- **Pass marks fixed first.** Every experiment's pass mark was written down *before* it ran, and never changed after the results came in.
- **Nothing in the setup was touched.** We never changed the data splits, the test data or Perch.
- **Uncertainty.** Confidence intervals (CIs) come from resampling whole recordings 500 times. "CI includes 0" means the change could be zero.

**Main measures.**
- **cmAP:** average ranking quality per species. No threshold.
- **Precision / recall / F1:** what the user actually sees at the detection threshold.

---

## Slide 2: the overview

All seven points are closed:

| # | Point | Verdict |
|---|---|---|
| 1 | Learnable calibration | Calibration stopped; **learned fusion adopted** |
| 2 | Family / class metrics | Done |
| 3 | Same-species overlap (DETR) | Done; crop pilot **NARROW** |
| 4 | Nicer tables | Done |
| 5 | Context-aware modelling | **Stopped, promising** |
| 6 | FFT inputs | **Fail** (audible), **avoid** (bats) |
| 7 | Literature review | Done (3 reviews) |

**System now:** learned fusion (LF-1) + hierarchical Platt calibration + threshold p ≥ 0.3.

---

## Slides 3–4: Point 1, learnable calibration

**The question.** Can the decision threshold be learned, and made to depend on context, instead of using one fixed number for everything?

**What we did.**
1. **Doc 16: five calibration methods**, all fitted on val:
   - one global threshold;
   - per-species thresholds;
   - per-group thresholds;
   - thresholds using species traits plus the window's context;
   - context only.

   Pass mark: test F1 up by +0.02 with the CI above 0.
2. **Your feedback:** tuning until the numbers look good is redundant, and the *mixing weights* should be learned. So in **doc 17** we replaced the hand-searched mixing weights with weights **learned per species on the training data**: `score = a·Perch + c·Head + b`.
   - These are pulled toward shared values for each taxon, so rare species don't get wild weights.
   - The head's scores were taken **out-of-fold**: each training window is scored by a head that never saw it.

**Results.**

| | Result | Verdict |
|---|---|---|
| Best calibration method on val (context) | test F1 −0.015 [−0.033, +0.006] | STOP |
| Best calibration method on test | +0.006 (needed +0.02) | Far below the mark |
| Learned fusion LF-1 vs searched weights | cmAP +0.001 [−0.011, +0.014]; test_region +0.005 | ADOPTED: as good, with nothing hand-set |
| New system vs old (test) | F1 0.611 → **0.647**; precision 0.755 → 0.780; recall 0.512 → 0.554; false alarms on empty windows 19.0% → 17.9% | Better on test, level on test_region |

**Two findings explain the results.**
- **Head A memorises its training windows.** It scores cmAP 0.979 on windows it was trained on, but 0.380 on windows it never saw. Mixing weights fitted on in-sample scores would trust the head far too much. That's why earlier stacking failed, and why we use out-of-fold scores.
- **The learned weights trust Perch more** than the searched ones did. Perch's share of the score:

  | | Birds | Frogs | Mammals |
  |---|---|---|---|
  | Searched | 0.42 | 0.03 | 0.51 |
  | Learned | **0.73** | **0.35** | **1.00** |

**What we infer.**
- **Calibration can't fix the missed detections, because the problem is missing data.** Of 18 species the system ranks well but misses, 16 have **no examples at all in val**. Calibration is fitted on val, so it has nothing to learn from for them.
- The defensible claim is: "**every fusion weight is now learned, and the system is as good or better.**"
- The F1 gain (+0.036, CI −0.007 to +0.086) was not the pre-registered measure, so we don't claim it as a proven improvement.

---

## Slide 5: Points 2 and 4, family / class metrics and tables

**The question.** How does the system do per taxon, family and species, not just overall? And can the tables be clearer?

**What we did.**
- Doc 15 computed, per species, family and taxon: average precision (ranking), precision, recall and F1, with CIs.
- On 18 Nov we **re-ran everything on the current system**.
- Output: `results/breakdown_lf1/tables.md`, with taxon tables, family tables, a "ranked well but missed" list, and every species in an appendix.

**Results (test, current system).**

| Taxon | Species | Macro AP | Perch alone | P / R / F1 |
|---|---|---|---|---|
| Birds | 68 | 0.626 | 0.610 | 0.89 / 0.46 / 0.61 |
| Frogs | 7 | 0.497 | 0.346 | 0.61 / 0.76 / 0.68 |
| Mammals | 7 | 0.315 | 0.414 | 0.93 / 0.87 / 0.90 |
| test_region birds | 47 | 0.422 | 0.418 | 0.60 / 0.36 / 0.45 |

**What we infer.**
1. **Most misses are threshold misses, not ranking misses.**
   - 583 of the 922 missed detections on test (63%) are in species the system ranks well (AP ≥ 0.7). The scores are in the right order but fall below the threshold.
   - 16 species rank well but are rarely detected; 13 of those are never detected.
2. **Frogs gained the most** from learned fusion: F1 0.47 → 0.68.
3. **Mammals' low average is the two bats.** They have AP 0.005 and no training data. On the 5 mammals Perch knows, the system scores 0.44 vs Perch's 0.41.
4. **Per-species numbers are fragile:**
   - 49 of 83 test species appear in **one** test recording;
   - AP barely depends on the amount of training data (Spearman ρ 0.07).
5. **More and better-covered data is the main lever,** not a new model.

---

## Slides 6–7: Point 3, overlap and the DETR idea

**The question.** Can a DETR-style detector separate overlapping calls, especially two animals of the **same** species calling at once?

**What we did.**
1. **Checked the labels** (doc 15). How often do boxes of the same species actually overlap?
2. **Built a clean call-level box set** (`data/derived/call_level/`):
   - removed 236 long "bout" boxes drawn around groups of calls;
   - 36,145 single-call boxes remain.

   | Boxes | Train | Val | Test | test_region |
   |---|---|---|---|---|
   | Birds (all have pitch bounds) | 14,999 | 1,718 | 1,505 | 628 |
   | Frogs (pitch bounds 41% / 76% / 2%) | 10,190 | 2,403 | 3,450 | 0 |
   | Mammals | 611 | 73 | 98 | 0 |
3. **Literature reviews** on detectors and on "crop then classify" (docs 18, 24).
4. **Oracle crop pilot** (doc 23, pre-registered). For each human-drawn call box, we cut the call out and asked Perch to name it, then compared with scoring the whole window.
   - **G1:** does cutting out the call still let Perch name it?
   - **G2:** when several species are in the window, does the crop pick the right one for each call?
   - Several crop styles were compared, with a confirmation run on val.

**Results.**
- **Same-species overlap barely exists in our labels.** 83 of 84 "overlaps" in test and test_region are bout boxes around call boxes, so there is **1 real case**.
- 25% of test bird windows have 2+ calls of one species, but **one after another** (median gap 2.0 s), not at the same moment.
- **Crop pilot** (G2 = gain in picking the right co-occurring species; pass mark +0.10):

| Crop | G1 naming change | G2 change | Verdict |
|---|---|---|---|
| V2: keep context, outside turned down 20 dB (test primary) | +0.020 ✓ | +0.039 ✘ | NARROW |
| V3: repeated crop (val primary) | −0.076 ✘ | +0.275 ✓ | Confirmation failed; stays NARROW |
| **V5: band-limited, time + pitch (reported)** | −0.023 test / **+0.047 val** | **+0.157 test / +0.225 val** | Met both marks on both sets |
| V5 where species overlap in time only | — | **+0.45 test / +0.27 val** | |
| V0: re-centre only | ~0 | ~0 | Re-centring does nothing |

**What we infer.**
- **The DETR "same-species overlap" story can't be tested or claimed on these labels.** There is only one example.
- **What the data *does* support:** finding and counting individual calls, and telling apart *different* species that call close together.
- **Perch can name a single cut-out call about as well as the whole window** (G1 holds), except calls under 0.5 s.
- **Telling co-occurring species apart needs the call isolated in time *and* pitch.**
  - Only the band-limited crop worked, especially when species overlap in time but not in pitch.
  - This favours **time-and-pitch box detectors** (YOLO, DETR) over cutting by time only.
- **Honest status:** the band-limited crop wasn't the pre-registered primary, so it is a **lead, not a claim**. It also used the **true** human boxes. An automatic detector is needed before it is useful (see the proposal).

---

## Point 4 (shares slide 5): nicer tables

**Done.**
- Clean fixed-decimal tables by taxon and family, a "ranked well but missed" list, and a species appendix (`src/b28`).
- Regenerated on the current system in `results/breakdown_lf1/tables.md`.
- Every doc since doc 15 uses the same style.
- The old Nov 16 deck was left unchanged, as you asked.

---

## Slide 8: Point 5, context-aware modelling

**The question.** Can context improve predictions?

**What we did.** Three pre-registered tests:

| Kind of context | Doc | Result |
|---|---|---|
| Inside the window: loudness, chorus size, rank | 16 | F1 −0.015 |
| Inside the window: fusion weights that change with the window's sound (gated fusion) | 17 | cmAP −0.007 |
| **Across windows:** the neighbouring windows' scores, plus the recording's max and mean for each species; weights learned on train | 19 | **cmAP +0.020 test [−0.010, +0.043]; +0.017 test_region; +0.018 val** |

**Verdict:** STOP. The pass mark needed the test CI above 0.

**What we infer.**
- **Context inside a 5 s window adds nothing.** Perch already uses it.
- **Context across windows gives our most consistent gain:** about +0.02 on all three independent sets. Birds keep calling, so a species that scores high next door and elsewhere in the recording is more likely to be here too.
- But the test set (152 recordings) is too small to prove +0.02. Two weak spots were noticed and recorded, not fixed after seeing test:
  - very small taxon groups got extreme weights;
  - very short recordings got slightly worse.
- **Next:** a version 2 with those fixes, judged on test + test_region pooled (281 recordings), and disclosed as a second attempt.

---

## Slide 9: Point 6, FFT / audio-signature inputs (and bats)

**The question.** Would FFT-based inputs help, especially for bats?

**What we did.**
1. **Audible species** (doc 25, pre-registered):
   - added 192 FFT summary features per window (64 bands of 250 Hz, unaffected by volume) to head A;
   - compared against head A alone.
2. **Bats** (docs 21, 22):
   - checked the data: the 31 ultrasonic recordings are all in test, 8 of them have bat boxes, and our copies are 32 kHz;
   - reviewed the bat-detection literature;
   - ran pilot P0: is there bat energy in the 11–16 kHz band of our copies?

**Results.**

| Test | Result | Verdict |
|---|---|---|
| Head A + FFT vs head A (test cmAP) | −0.005 [−0.030, +0.013]; test_region +0.008 | **FAIL** |
| FFT features alone | cmAP 0.07 (Perch features: 0.39) | Weak on their own |
| Bat energy inside vs outside bat boxes (8 recordings) | −1.6 to +0.2 dB; 0 of 8 reached +3 dB | **AVOID** |

**What we infer.**
- **Perch's front end (a mel spectrogram) already captures what an FFT summary would add.**
- **Bats can't be done from our copies.** At 32 kHz, nothing above 16 kHz survives. Bat calls (Tadarida ~14–18 kHz, Taphozous ~30 kHz) leave only faint traces, buried under steady 11–16 kHz noise.
- **Bats need the original 384 / 312.5 kHz files** (which exist) plus training data, since all bat recordings are in test. We prepared questions for the team (doc 21 §7).

---

## Slide 10: Point 7, literature review

**Three reviews, each checked against our own data:**

| Doc | Covers | Main takeaways |
|---|---|---|
| 18 | Treating spectrograms as images: PANNs, AST, PaSST, HTS-AT, BEATs, BirdSet; detectors (DETR on beluga calls, RF-DETR / YOLO on birds, SEDT, YOHO); MixIT; BirdCLEF context models | General-audio models lose to bird-specialised models like Perch, so **keep Perch**. Box detection on our bird spectrograms is feasible. Context across windows is a known trick, so we tested it (point 5). |
| 21 | Bat detection: commercial tools, BatDetect2, foundation models, Indian call libraries | Commercial tools agree on species only ~40% of the time. Detectors transfer across regions better than species labels. No peer-reviewed Indian deep learning bat detector exists. |
| 24 | Crop-then-classify in bioacoustics, speech and sound event detection | Two-stage systems often win (ANIMAL-SPOT, BirdVoxDetect). Short segments embed poorly, so avoid zero padding. The detector's quality caps everything. **Time-only crops can't separate simultaneous calls**, which is why we tested the band-limited crop. |

---

## Slide 11: the proposal, splitting the audio at the calls

**The idea.** Instead of giving Perch the whole 5 s window only:
1. **split the window into individual calls** with a trained call detector;
2. name each call separately;
3. combine those names with the normal whole-window scores.

**The architecture (as on the slide).**
- **Left branch, exists now:** Perch on the full clip gives scores for all 362 species, so nothing the current system finds is lost.
- **Right branch, to build:**
  - **call detector (the splitter):** draws one box per call, with start/end time and low/high pitch. It is trained on our 26,018 human-drawn train boxes;
  - **crop each box:** the band-limited crop from point 3;
  - **name each box:** one species per box.
- **Aggregation model:** for each species, combines the full-clip score, any box that named this species, and how confident the detector was about that box. The dashed line on the slide is that confidence: a weak box can't create a false alarm.

**Why split at the calls, not at fixed points.** We tested fixed splitting first, after the meeting:
- **Doc 27, fixed splits:** we split each window into 4 pitch bands, 3 time pieces, or 8 channels from Google's MixIT separation model, ran Perch on every piece, and combined the pieces two ways (max, or learned weights).
  - **Nothing helped.** MixIT made overlapping species *worse*.
  - A control (the same refit without any pieces) showed that the small gain came from **refitting the weights, not from the pieces**. The learned weight on the pieces was close to 0.
- **Doc 28, species-guessed crops:** an automatic version of the band-limited crop, using each likely species' typical pitch band and loudest stretch.
  - The crop **did land on the real call** (95% of the time).
  - But it also raised the scores of species that **weren't there**, so ranking didn't improve (+0.007, needed +0.02). We stopped at val; test was never touched.
- **Point 3:** with the **true** call box, the band-limited crop improved picking the right species by **+0.45** in time-only overlap.

**What we infer for the proposal.**
- Perch on the full clip already hears what fixed splits contain.
- Knowing *where each call is* helps a lot. Guessing doesn't, because guesses also raise absent species.
- So the missing piece is a component that has **learned whether a call is present**: a trained call detector.

**First test (stop rule).** Can the detector find the **quiet** call when another species is calling at the same time? If not, we stop before building the rest.

**Known risks.**
- Labels mark only the target species, so unboxed calls exist and must be treated as "unknown", not "no call".
- Frog boxes mostly lack pitch bounds.
- 25% of calls are under 0.13 s.
- There are few overlap examples (83 time-only windows in test).

---

## One-line answers for the viva

| Point | What we did | Result | Inference |
|---|---|---|---|
| 1 | Tested 5 calibrations; learned the fusion weights on train | Calibration failed; learned fusion adopted (F1 0.611 → 0.647 on test) | The gap is missing data, not calibration; all weights are now learned |
| 2 | Per-taxon / family / species metrics on the current system | 63% of misses are in well-ranked species | Misses are threshold misses caused by data coverage |
| 3 | Label audit, call-level boxes, oracle crop pilot | 1 real same-species overlap; band-limited crop +0.45 in time-only overlap | DETR same-species claim is untestable; time + pitch isolation is the lead |
| 4 | Regenerated clean tables | `results/breakdown_lf1/tables.md` | Done |
| 5 | Within-window and across-window context | Within: nothing. Across: +0.02 on all three sets, CI includes 0 | Across-window context is promising; needs a larger test |
| 6 | FFT features; bat energy pilot | FFT −0.005; bats 0 of 8 | Perch's front end is enough; bats need the original recordings |
| 7 | Three literature reviews | Keep Perch; box detectors feasible; time crops can't split simultaneous calls | Pointed us to context (5) and time + pitch crops (3) |
| Proposal | Split audio at detected calls, then name and combine | Fixed splits and guessed crops failed; true boxes +0.45 | Build a trained call detector; first check it finds quiet calls |

## Files

| Point | Docs | Results |
|---|---|---|
| 1 | 16, 17 | `results/calibration_v2`, `learned_fusion`, `calibration_lf1` |
| 2, 4 | 15 | `results/breakdown_lf1/tables.md` |
| 3 | 15, 23, 24 | `results/crop_naming`, `crop_naming_val`; `data/derived/call_level` |
| 5 | 16, 17, 19 | `results/temporal_context` |
| 6 | 21, 22, 25 | `results/bat_pilots`, `fft_pilot` |
| 7 | 18, 21, 24 | — |
| Proposal | 27, 28, 29 | `results/splitting`, `results/species_views` |
| Full report / deck | 26 / `PAM_India_7Points_Deck.html` | |
