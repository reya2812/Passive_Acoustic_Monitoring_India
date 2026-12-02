# Check-in: the two-branch architecture — what we did, what we found, what's next

This is the explainer for the check-in deck (`PAM_India_Checkin_Architecture.html` / `.pdf`). It goes top to bottom in the same order as the slides. Detailed results are in docs 31–46; doc 43 is the full log.

---

## 0. Background in one paragraph

- We cut field recordings from India into 5-second clips. For each clip, the system says which of 362 birds, frogs and mammals are calling.
- Our current system (**LF-1**) combines Google's Perch model (run on the whole clip) with our own small classifier (Head A), using learned weights per species.
- We test on two sets:
  - **test**: new recordings from the same places;
  - **Jharkhand**: a state the model never saw in training.
- The number used throughout is the **ranking score (macro AP)**, 0 to 1, higher is better. It asks: does the model give its highest scores to the clips that really contain the species? It is averaged over species.

## 1. What we agreed at the last meeting

The professor's direction:
1. **Keep the whole-clip Perch branch** for context.
2. Add a **call detector** that finds *where* calls are (not *which* species), then run Perch on each call.
3. **Combine the branches with learned weights**, not hand-set ones.
4. Test **silence instead of noise** around each call, on the same 5 s timeline.
5. Try a **group-specific model** (e.g. BirdNET for birds) next to Perch.

So the architecture is:

```
5 s clip ─► Perch on the whole clip ───────────────────┐
         ├► Head A (our classifier) ───────────────────┤
         ├► call detector ─► each call ─► Perch ───────┼─► learned weights per species ─► scores
         └► BirdNET (birds only) ──────────────────────┘
```

**How each call is fed to Perch:** a 5 s window centred on the call, with everything outside the call turned down by 20 dB.

**How we judge it:**
- Every new branch is compared with a **refit control**: the same learned-weight fit without the new branch. Refitting alone can add a little, so this keeps the comparison fair.
- We also report the current system (LF-1).
- Every rule for "it works / it doesn't" was written down **before** the result.

## 2. Step 1 — does the design work if the calls are found perfectly?

**Why:** before building a detector, check the best case. Use the calls that people marked by hand as a stand-in for a perfect detector. If even that doesn't help, a detector isn't worth building.

**Result:**

| System | Test | Jharkhand |
|---|---|---|
| Current system (LF-1) | 0.583 | 0.422 |
| Refit control | 0.588 | 0.426 |
| + human-marked calls (time and pitch) | 0.645 | 0.429 |
| **+ human-marked calls (timing only)** | **0.651** | **0.469** |
| + silence around calls, same timeline (professor's idea) | 0.573 | 0.397 |

**What it means:**
- **The design works.**
  - With human-marked calls, test goes from 0.588 to 0.645, +0.057 (95% CI +0.035 to +0.082).
  - With call **timing only** (no pitch range), it goes to **0.651**, +0.063 (CI +0.038 to +0.082). It also improves the unseen region: Jharkhand +0.043 (CI +0.015 to +0.061).
- **The detector only needs to find *when* a call happens, not its pitch.** Timing alone is as good on test, and better on Jharkhand. Mammals are the one group where the pitch range helps.
- **Gains by group:** mostly birds and mammals; frogs don't change.
- **Silence around the call, on the same timeline, made things worse:** test −0.014, Jharkhand −0.029. Recall when several species call at once also fell (−0.054). Re-centring the call and turning the rest down by 20 dB works better than silencing it in place.

## 3. Step 2 — an automatic call detector

We built two detectors. Both only say where calls are, not which species.

1. **Box detector (YOLO):**
   - draws boxes on the spectrogram;
   - finer time resolution and background-noise removal per recording;
   - trained on all training recordings.
2. **Time-only detector** (because step 1 showed timing is enough):
   - a small neural network (a CRNN) that says "call / no call" every 10 ms;
   - trained on all call types: birds, frogs and mammals.

To keep the final test honest, the weights are fitted on recordings each detector never saw (a second copy trained on the other half of the data).

**Result: share of calls found, per recording:**

| Detector | Validation | Test | Jharkhand |
|---|---|---|---|
| Box detector (YOLO) | 0.57 | 0.24 | 0.51 |
| Time-only detector | 0.56 | 0.28 | 0.40 |

**What it means:**
- Both pass the pre-set check on validation (≥ 0.50), but **on test they find only about 1 in 4 calls per recording**. They learn patterns specific to the recordings they trained on and don't carry over well.
- The time-only detector is much better on very short calls (32% vs 4% on test) and also finds frog calls.
- Generalising to new recordings is the hard part.

## 4. Step 3 — the full system with the automatic detector, plus BirdNET

| System | Test | Jharkhand | Birds (test) |
|---|---|---|---|
| Current system (LF-1) | 0.583 | 0.422 | — |
| Refit control | 0.588 | 0.426 | 0.632 |
| + call detector | 0.590 | 0.423 | — |
| **+ call detector + BirdNET** | **0.607** | **0.451** | **0.656** |
| *Best possible (human-marked timing)* | *0.651* | *0.469* | — |

**What it means:**
- **The detector branch on its own adds about nothing** (+0.003, CI −0.018 to +0.018). The detectors miss too many calls on new recordings. Where they do fire, they also pick up sounds of species nobody labelled, insects and noise, so the per-call branch gets the wrong sounds.
- **BirdNET helps birds.** Adding it improves bird ranking by +0.030 on test (CI +0.007 to +0.038) and Jharkhand by +0.036. By the pre-set rule, BirdNET is **kept**.
- **The full automatic system** (whole clip + Head A + detector + BirdNET) scores **0.607 on test vs 0.583 for the current system**, +0.024 (CI +0.003 to +0.032).
  - Against the refit control it is +0.019, just short of the bar we set (CI −0.001 to +0.029).
  - BirdNET and the detector together give more than the two separately. We are still checking why before claiming the number.

## 5. Takeaways

1. **The design is right.** When calls are found, it raises the ranking score from 0.588 to 0.651 on test and helps in the unseen region. Timing alone is enough.
2. **The bottleneck is finding calls automatically on new recordings.** Our detectors find about half the calls on validation but only about a quarter on test.
3. **BirdNET is a useful second opinion for birds** (+0.03), and it is kept.
4. **Your silence idea was tested.** Turning the rest down and re-centring the call worked better than silencing it on the same timeline.
5. **Recall when several species call at once has not improved yet.** That remains the open problem.

## 6. Next steps

1. **How good does a detector need to be?**
   - Take the human-marked calls, keep only 70 / 50 / 30% of them, and add false alarms.
   - This shows how much each costs, and whether better detectors can realistically close the gap.
   - Cheap: no training.
2. **Confirm the BirdNET + detector combination.** Explain why the two together give more than separately; if it holds, the +0.02 gain over the current system can be claimed.
3. **Give the call branch a species hint.** Only use detected calls where Perch suspects a labelled species, instead of every sound the detector finds.
4. **Overlapping species:** needs a dedicated idea (e.g. training on artificially mixed clips).
5. **Still open from the meeting:** frog and mammal specialist models, and a transformer head.

---

## Appendix — also tried, not in the deck (for questions)

These were run and gave no gain, so they are left out of the slides:
- **A fixed grid instead of a detector**: Perch on 27 fixed tiles per clip. +0.001 on test.
- **Sound separation (bird MixIT) with the noise filter** from a new preprint (Hopping et al., 2026, Amazon data). +0.001; the learned weights ignored it.
- **YOLO boxes used for timing only**: +0.002.
- **A test of the preprint's claim** that Perch's softmax suppresses a second species: a second bird lowers the first bird's score in both Perch and BirdNET (BirdNET more). So it is general masking, not a Perch quirk.
- **Quality control:** a GPU memory crash had silently left some clips unscored in three runs. It was found, fixed and re-run. The conclusions did not change, and every job now checks that all clips are scored.
