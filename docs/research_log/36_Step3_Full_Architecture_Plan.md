# 36 — Step 3: the full architecture with the automatic detector (plan, written before any step-3 result)

Written 2026-11-27, overnight on autopilot (the user asked for this to run without approvals). The rules below are fixed before any step-3 number exists.

## The architecture (as agreed with the professor at the last meeting)

```
5 s clip ──► Perch (whole clip) ─────────────────────────────┐
         └─► Head A (on whole-clip Perch embedding) ─────────┤
         └─► call detector (WHERE only) ─► each box ─► Perch ─┤──► learned per-species weights ──► species scores
                                                             │    (shrunk to group weights)
          [optional] bird specialist (BirdNET, whole clip) ──┘
```

- **Whole-clip branch kept** for context (professor's point).
- **Detector finds calls only**, not species (professor's clarification).
- **Learned weights**, not hand-set (previous meeting's point).

### Per-call input

- The per-call input is **V5**: 5 s centred on the call, the rest turned down 20 dB, band-limited to the box.
- The professor suggested silence on the same 5 s timeline (SIL). It was tested in doc 32 and **hurt** (Jharkhand −0.041, overlap recall −0.054), so V5 is used. This is reported to the professor as a tested result, not dropped silently.

## Which detector

- Chosen by doc 35's val gate: v2b if it passes, otherwise the best of v1 / v2a / v2b by val recording-mean recall.
- Confidence threshold = that detector's val-picked threshold.
- Honest training data for the fusion weights: boxes on the fusion-fitting half of train (`train_fit`) come from a detector that **never saw those recordings**:
  - v2a, if v2 is used;
  - v1, if v1 is used (both were trained on `det_train` only).
- val, test and test_region boxes come from the chosen detector.
- At most the 10 highest-confidence boxes per window. Windows with no detected box fall back to the whole clip (box features = P), as in doc 31.

## Fit and measures

Identical to doc 31 (`b47`):
- per species `s = a·P + c·H + d·Bmax + e·Bmean + b`, weights ≥ 0;
- train subset = `train_fit`;
- λ picked on val;
- compared with the **NONE** refit control and with LF-1;
- measures: macro AP (bootstrap over recordings) and CSR, test and test_region.

## Decision rule (same sizes as doc 31, applied to detector boxes)

- **ADOPT the architecture**: test cmAP vs NONE ≥ +0.02 with CI lower bound > 0, and test_region ≥ −0.01.
- **PARTIAL**: test cmAP vs NONE > 0 with CI lower bound > 0, but below +0.02 (or test_region fails). It helps, but less than the bar.
- **NOT YET**: no gain with CI lower bound > 0. The detector is the bottleneck; doc 32's perfect-box ceiling still stands.

Also reported:
- share of doc 32's perfect-box gain kept (detector gain ÷ +0.047);
- gain within windows the detector put boxes in.

## Bird-specialist branch (only if time allows; reported, not part of the decision above)

The professor suggested group-specific models next to Perch.
- Run **BirdNET** (whole clip, 3 s segments, max over the 5 s window) for bird species that map to BirdNET's labels by scientific name.
- Add its score as one more learned-weight feature for those species. Evaluate with the same b47 machinery vs the system without it.
- **Decision**: keep it if test cmAP on birds improves by ≥ +0.01 with CI lower bound > 0, and Jharkhand ≥ −0.01.

## Not done tonight

- Frog and mammal specialist models: no suitable off-the-shelf model was identified.
- The transformer head: the professor raised it as a direction; it needs its own plan.
