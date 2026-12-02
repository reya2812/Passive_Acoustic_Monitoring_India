# 51. Morning summary, 28 Nov: what ran overnight

All results are in doc 49. The deck is `PAM_India_Final_Journey.html` / `.pdf` (12 slides), and the slide-by-slide explainer is doc 50.

## Results in plain words

1. **Our system vs Perch.**
   - Ranking: LF-1 is about level with Perch (0.609 vs 0.581 on Perch's 341 species; the CI just touches 0).
   - Deciding which species are present: LF-1 is clearly better. At the same precision (0.79 vs 0.78), recall is 0.49 vs 0.31 and F1 is 0.61 vs 0.44. Frogs score 0.50 vs 0.35.
   - Use the second point as the headline.
2. **Two-branch design.** With human-marked call timing it gives **+0.073** over LF-1, the biggest gain in the project.
3. **How good a detector must be (new).** Gain by share of calls found:

   | Calls found | Gain |
   |---|---|
   | 100% | +0.063 |
   | 70% | +0.052 |
   | 50% | +0.027 |
   | 30% | +0.013 |

   - False alarms barely hurt.
   - Our detectors find about 28% of calls on new recordings. That explains why they add about 0, and it sets a clear target: **find ≥ 50% of calls on new recordings.**
4. **Simple vs learned combination.**
   - With good call timing, learned weights are needed (+0.028 over simple).
   - With detector boxes, a simple average is enough.
   - The variable number of calls is handled by taking the max and mean over calls per species. Extra slots added nothing.
5. **Detector + BirdNET "more than the sum": not real.** At a fixed setting it equals BirdNET alone. BirdNET's own gain is real.
6. **PANNs (ready-made sound detector): stopped.** It found 22% of calls on val.
7. **Frog / mammal specialists.**
   - No frog model covers our species.
   - PANNs for mammals: a borderline keep on top of BirdNET, almost all from dogs.
8. **Recommended system now:** LF-1 + BirdNET. Precision equal to Perch, recall 0.53, Jharkhand +0.046.

## Still running on the HPC

**RT-DETR** (the DETR-family detector the supervisor suggested):
- **Run 1** crashed. Training was improving, then from epoch 4 the losses became NaN (invalid).
- **Run 2** (job 18027):
  - settings: no mixed precision, AdamW at learning rate 1e-4, 25 epochs;
  - trains stably, but slowly: about 19 min per epoch;
  - val mAP50 after 4 epochs: 0.11 (YOLO reached about 0.3);
  - it should finish around midday.
- **Next in the queue** (job 18028): the all-species version and the full-system test. They start automatically after run 2.
- **Not started:** the original HF DETR. The plan runs it only if RT-DETR trains cleanly, and run 1 didn't.

## Files

| File | What it is |
|---|---|
| `49_Meeting2_Work_Results.md` | All results, with the full table |
| `50_Final_Journey_Explainer.md` | Slide-by-slide script |
| `PAM_India_Final_Journey.html` and `.pdf` | The deck |
| `43_Since_Last_Meeting_Full_Report.md` | Section 12 added |
| `results/plan48/` | Raw outputs |

Nothing was pushed to the team repo.
