# 41 — Two quick checks: results (against the doc 40 rules)

> **Correction (2026-11-27, 11:20):** some GPU scoring processes ran out of memory and crashed without stopping the run. Doc 32's V5 human-box scores were missing for 5,935 of 21,635 windows (27%; 397 on test), and the doc 41 grid for 2,024 windows (7%). Those windows fell back to whole-clip Perch. Doc 41 check A (timing only) and doc 38 were complete. The numbers marked here are being re-run with full coverage (job 17773); do not quote them until the re-run is in. In particular, doc 41's "removing the pitch limits raised the gain" compares a complete run with an incomplete one.

> **Re-run done (job 17773, full coverage).** Check A was already complete and is unchanged. Corrected doc 32 (pitch limits): test 0.645 (+0.057), Jharkhand +0.003. So timing only is about equal on test (0.651) and clearly better on Jharkhand (+0.043). Corrected grid alone: +0.001 [−0.016, +0.023], CSR −0.063 → NOT YET. Corrected grid + BirdNET: 0.618, vs NONE +0.031 [+0.007, +0.049], vs detector + BirdNET +0.011 [−0.003, +0.028]; still super-additive, not trusted. Outputs: `results/quick_checks/hpc/grid/eval*_fixed/`.


Run 2026-11-27, 09:30–10:20 IST, Plaksha HPC job 17741. Results are in `results/quick_checks/hpc/`.
- Comparison system (NONE): test cmAP 0.588, Jharkhand 0.426.
- LF-1: test 0.583.

## Check A — human boxes with timing only (no pitch limits): **TIME IS ENOUGH**

| Minus NONE | Diff | 95% CI |
|---|---|---|
| test cmAP | **+0.063** | [+0.038, +0.082] |
| Jharkhand cmAP | **+0.043** | [+0.015, +0.061] |
| co-occurring-species recall (CSR) | −0.004 | [−0.022, +0.016] |

- Test cmAP is 0.651. Doc 32's human boxes *with* pitch limits gave 0.635 (+0.047, Jharkhand +0.001).
- **Removing the pitch limits did not lose the gain; it raised it.** The bigger change is on Jharkhand, from +0.001 to +0.043.
- So the band-pass was not helping, and may have been hurting.
- Share of doc 32's gain kept: 134%.
- By taxon (test):

  | | Timing only | Doc 32 (with pitch) | NONE |
  |---|---|---|---|
  | Birds | 0.705 | 0.678 | 0.632 |
  | Frogs | 0.491 | 0.490 | 0.495 |
  | Mammals | 0.354 | 0.439 | 0.317 |

- For mammals, the pitch limits did help.
- The learned weights now lean heavily on the call branch: bird median weight 0.69, vs 0.13 for whole-clip Perch.

**Meaning:** the detector only has to find **when** a call happens, not its pitch range. Today's detector already gets timing right about twice as often as full boxes (test time recall 0.53 vs 0.27, doc 37). The next detector should be a time-only call detector.

## Check B — fixed 27-tile grid, no detector: **NOT YET**

| Minus NONE | Diff | 95% CI |
|---|---|---|
| test cmAP | +0.007 | [−0.010, +0.022] |
| Jharkhand cmAP | +0.009 | [−0.018, +0.037] |
| CSR | **−0.068** | [−0.096, −0.040] |

- The grid on its own does not help, and it hurts co-occurring species. Taking the max over 27 tiles raises absent species too.

### Reported only (not part of a decision): grid + BirdNET

- Test cmAP is 0.632. Minus NONE: +0.044 [+0.015, +0.057]; Jharkhand +0.042 [+0.009, +0.075]; CSR −0.052 [−0.081, −0.023].
- It beats doc 38's detector + BirdNET system (0.607): test +0.025 [+0.005, +0.037]; birds +0.030 [+0.006, +0.045]; Jharkhand +0.017 [−0.005, +0.036].
- **Not yet trusted:**
  - Grid alone gives +0.007 and BirdNET alone +0.007, but together +0.044. That is far more than the two added up.
  - The same happened with the detector (−0.005 and +0.007 alone, +0.019 together).
  - So something in how the two branches are fitted together may be inflating the result. This has to be explained before any claim is made.
  - It also costs co-occurring-species recall (−0.052).

## What this means for the plan

1. **Build a time-only call detector.**
   - Human timing alone gives the best result so far: test 0.651, Jharkhand +0.043. The detector does not need pitch.
   - It could be the current YOLO reduced to time intervals, or a dedicated 1-D event detector.
   - Short calls remain the hard part.
2. **Drop the band-pass** from the per-call view for birds (keep it as an option for mammals).
3. **Investigate the branch + BirdNET interaction** before trusting any combined number (grid + BirdNET 0.632, detector + BirdNET 0.607).
   - Check: refit with the same λ for all candidates.
   - Check: add BirdNET only for bird species, with no duplicated P for non-birds.
4. The grid alone is not a replacement for a detector.

## Honest caveats

- Check A uses human timing. It is a ceiling, not a working system.
- With timing only, the views are not limited to the call's pitch band. For calls in the same moment, other species' calls are included. That did not hurt CSR here (−0.004).
