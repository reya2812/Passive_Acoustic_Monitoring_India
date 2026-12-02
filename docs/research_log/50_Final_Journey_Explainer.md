# 50. The whole journey: explainer for the final deck

This doc goes with `PAM_India_Final_Journey.html`, which has 12 slides. It walks through the deck one slide at a time and says what to say on each.
Every number comes from doc 49 and `results/plan48/wp1/table.md`, unless a slide names another source.

**About the numbers.** "Ranking" is macro AP over Perch's 341 species on test, which is the fair column for comparing Perch with us. Precision, recall and F1 all use the same calibration for every system.

---

**1. Problem.**
- Name which of 362 species are calling in every 5 s clip of Indian field recordings.
- What makes it hard: several species call at once, calls are short and faint, and most species have few examples.
- Two test sets: **test** (new recordings from known sites) and **Jharkhand** (a state never seen in training).

**2. Standalone Perch 2.0.**
- Ranking 0.581, Jharkhand 0.418.
- At a sensible threshold it names only 31% of the species actually present.
- Frogs score 0.35.
- 21 of our species are not in its vocabulary.

**3. Our system, LF-1.**
- What it is: Perch plus our own classifier (Head A), combined with learned weights per species, then calibrated.
- Ranking 0.609 vs Perch's 0.581. That is +0.028, and the CI just touches 0, so call it "about level, slightly better".
- **The real gain is in the decision.** At the same precision (0.79 vs 0.78):
  - recall goes from 0.31 to 0.49;
  - F1 goes from 0.44 to 0.61;
  - frogs go from 0.35 to 0.50.
- This is the answer to "is our model better than Perch": it finds about 58% more of the species that are present, without more false positives.

**4. Why calls matter.**
- Recall is 0.59 where calls don't overlap, and 0.30 where different species overlap in time (doc 29).
- A second bird masks the first in both Perch and BirdNET (doc 46). So the problem is general to whole-clip models; it isn't a quirk of Perch's softmax.
- That motivates looking at each call on its own.

**5. Two-branch design, best case.**
- With the people-marked call timing, the call branch adds **+0.073 [+0.042, +0.093]** over LF-1, and F1 rises to 0.68. This is the largest gain in the project.
- Timing alone is enough; pitch is not needed (doc 41).

**6. Detectors.** Four were tried:

| Detector | Calls found, val | Calls found, test |
|---|---|---|
| YOLO (boxes) | 0.57 | 0.24 |
| CRNN (time only) | 0.56 | 0.28 |
| PANNs (zero-shot) | 0.22 | 0.18 |
| RT-DETR | see doc 49, WP4 | see doc 49, WP4 |

- The trained detectors work on recordings like their training data and miss most calls on new ones.

**7. How good must a detector be?**
- Test setup: we removed human-marked calls at random and added realistic false alarms.
- Gain by share of calls kept:

| Calls kept | Gain |
|---|---|
| 100% | +0.063 |
| 70% | +0.052 |
| 50% | +0.027 |
| 30% | +0.013 (not significant) |

- False alarms cost little.
- Our detectors sit at about 28%, exactly where the curve says the gain is about zero. This explains the detector results rather than contradicting the design.

**8. BirdNET.**
- Added as a bird specialist: Jharkhand +0.046 [+0.007, +0.068], recall 0.53.
- Shuffling its species columns removes the gain, so the gain is real content, not extra parameters.
- The earlier "detector + BirdNET is more than the sum" did not hold at a fixed setting, so we do not claim it.

**9. Simple vs learned combination.**
- With good call timing, learned weights beat the best simple average by +0.028 [+0.010, +0.056].
- With detector boxes, a simple average does as well.
- Variable number of calls: we take the max and mean per species over calls, which gives a fixed-size input. Extra slots (2nd and 3rd call, call count) added nothing.

**10. Full table.**
- Every system, scored the same way.
- Best automatic system: CRNN + BirdNET, learned, at +0.031 [+0.001, +0.044] over LF-1. Doc 49's WP3 shows most of that is BirdNET.

**11. What did not work.**

| Idea | Result |
|---|---|
| Silence around calls | Jharkhand −0.041 |
| Automatic detectors | About 0 gain |
| Zero-shot PANNs | Misses short calls |
| MixIT separation | Switched off by the learned weights |
| Frog specialist | No model exists |
| Mammal specialist (PANNs) | Borderline; dogs only |

- All of these trace back to one gap: finding calls on new recordings.

**12. Where it stands.**
- **Deliverable:** LF-1 + BirdNET.
- **Proven design:** two branches with learned weights.
- **Clear target:** a detector that finds ≥ 50% of calls on unseen recordings, most likely reached by labelling calls from more sites.
