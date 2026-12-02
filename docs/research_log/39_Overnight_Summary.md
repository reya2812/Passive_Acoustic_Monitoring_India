# 39 — Overnight summary (2026-11-27, autopilot)

Everything ran on the Plaksha HPC. Each decision used a rule written down **before** its result (docs 35, 36). Nothing was pushed to the team repo, and the Nov 16 deck was not touched.

## Headline

| System | test cmAP | Jharkhand cmAP | test birds |
|---|---|---|---|
| LF-1 (current system) | 0.583 | 0.422 | — |
| Refit control (NONE) | 0.588 | 0.426 | 0.632 |
| + detector-box branch | 0.583 | 0.415 | 0.625 |
| **+ detector boxes + BirdNET (new full system)** | **0.607** | **0.451** | **0.656** |
| *(ceiling: human boxes, doc 32)* | *0.635* | — | — |

- **The new full system beats LF-1 on test:** +0.024, CI [+0.003, +0.032]. It is the best automatic result so far.
- **Against the stricter refit control:** +0.019, CI [−0.001, +0.029]. That just misses the pre-set bar, so call it promising, not proven.

## Decisions against the pre-set rules

1. **Detector v2 (doc 37): PROCEED.**
   - Val recording-mean recall was 0.57 (v1: 0.45).
   - Jharkhand improved a lot (0.29 → 0.51).
   - Test is weak: 0.24 per recording, and short calls (< 0.3 s) only 4%.
2. **Detector-box branch alone (doc 38): NOT YET.**
   - Test vs control −0.005 [−0.017, +0.007].
   - It keeps about 0% of the human-box gain (+0.047).
   - The architecture works with good boxes, but **the detector is the bottleneck** on recordings it hasn't seen.
3. **BirdNET bird branch (doc 38): KEEP.**
   - Birds test +0.030 [+0.007, +0.038]; Jharkhand +0.036 [+0.016, +0.060].

## What the professor asked for, and where it stands

| Point from the meeting | Status |
|---|---|
| Keep the whole-clip Perch branch for context | Done: it is still a branch, and it gets the largest learned weight |
| Detector finds WHERE, not WHAT | Done: class-agnostic YOLO11 (v2); Perch names each box |
| Combine with learned weights | Done: per-species weights ≥ 0, shrunk to group weights |
| Silence (not noise) on the same timeline | **Tested, hurt** (doc 32: Jharkhand −0.041, overlap recall −0.054); kept the turned-down version (V5) |
| Group-specific models (e.g. BirdNET) | Birds: done, KEEP. Frogs / mammals: no ready model found |
| Transformer head | Not started (needs its own plan) |
| Reproduce the human-box gain automatically | Not yet: the ceiling +0.047 is real, the detector gives ≈ 0 |

## Interesting, but not a pre-registered claim

- BirdNET alone hurts co-occurring species (CSR −0.057): it names one dominant bird.
- With detector boxes added, CSR recovers (+0.015) and the gain is larger than either branch alone. The boxes may help with overlap while BirdNET helps naming. This is a hypothesis to test properly.

## Suggested next steps (pick in the morning)

1. **Better detector on unseen recordings** (the main bottleneck).
   - Time-only boxes: time recall is already 0.53 vs 0.27 with frequency.
   - Or a short-call focus.
   - Or train on more varied recordings.
2. **Confirm the combined system** with its own pre-registered test.
3. Frog / mammal specialists and the transformer head.

## Files

- Docs: 35 (detector v2 plan), 36 (step 3 plan), 37 (detector v2 results), 38 (step 3 + BirdNET results).
- Results: `results/detector_v2/hpc/`, `results/step3/hpc/`.
- Scripts: `src/b49`–`b56`, `src/hpc_*.sh`.

**Caveat:** BirdNET's weights are CC BY-NC-SA (non-commercial). They are fine for academic work.
