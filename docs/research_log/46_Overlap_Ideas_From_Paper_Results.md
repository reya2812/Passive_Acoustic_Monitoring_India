# 46 — Two ideas from the Hopping et al. preprint: results (against the doc 44 rules)

Run 2026-11-27 on Plaksha HPC CPUs.
- Test 1: job 17782.
- Test 2: job 17783 (1 h 57 min, 32 MixIT workers).

Coverage was checked: all 30,279 windows were scored for both MX and MXF.

## Test 1 — does a second singing bird push down Perch's score for the first? **PERCH PENALISED, NOT SPECIFIC**

**Setup:**
- 1,500 controlled train mixes, covering 191 target species from 582 recordings.
- Each single-species bird clip is mixed with a clip of a different bird species (A + B), or with an empty clip (A + E).
- Penalty = the extra drop caused by the other bird, beyond the drop caused by added sound, in SDs of the score.

| | Drop from other bird | Drop from added sound | **Penalty** | 95% CI |
|---|---|---|---|---|
| Perch 2.0 (softmax-trained) | −0.42 | −0.20 | **−0.22** | [−0.26, −0.18] |
| BirdNET v2.4 (per-class sigmoid) | −0.65 | −0.32 | **−0.32** | [−0.38, −0.27] |
| Perch minus BirdNET | | | +0.10 | [+0.07, +0.14] |

**Reading:**
- A second bird singing at the same time lowers the first bird's score in **both** models, more than added non-bird sound does.
- BirdNET, which has no softmax, is hurt **more**. So the paper's "softmax penalty" is not the explanation on our data.
- Masking by a co-occurring call is a general weakness of whole-clip classifiers. This supports isolating calls, or separating them, as the way to attack the overlap problem.

## Test 2 — MixIT separation branch with the paper's noise-channel filter: **NOT YET**

**Channel classes** (all windows × 8 channels):

| Class | Share |
|---|---|
| Active | 52.6% |
| Silent | 32.4% |
| Tonal insect | 14.4% |
| Broadband | 0.6% |

3.8% of windows had no active channel (they fall back to whole-clip Perch).

**Results, minus NONE:**

| Branch | test cmAP | Test diff | Jharkhand | **CSR** | Decision |
|---|---|---|---|---|---|
| **MXF (noise-filtered)** | 0.589 | +0.001 [−0.004, +0.007] | −0.004 [−0.016, +0.014] | −0.003 [−0.010, +0.006] | **NOT YET** |
| MX (all 8 channels, reported) | 0.580 | −0.008 [−0.021, +0.001] | −0.005 | **−0.060** [−0.082, −0.041] | — |

**Learned weights**, median for birds:

| Branch | Whole-clip Perch | Max over separated channels |
|---|---|---|
| MXF | 0.79 | 0.04 |
| MX | 0.73 | 0.06 |

The fit essentially **ignores** the separated channels for birds and frogs. Mammals give them some weight (0.31).

**Reading:**
- **The paper's noise filter does what it should.** Without it, separation damages co-occurring-species recall badly (−0.060, the same as doc 27's −0.046). With it, the damage is gone (−0.003).
- **But it adds nothing.** Neither cmAP nor CSR improves; the learned weights switch the branch off.
- Likely reasons:
  - MixIT runs at 22.05 kHz, so the channels lose everything above ~11 kHz.
  - Separation artefacts are something Perch was not trained on.
  - Bird MixIT was trained on other soundscapes.
- For the paper's purpose (counting clusters), these flaws matter less than for naming species.

## What this means

1. The overlap problem is **masking**, common to Perch and BirdNET, not a Perch quirk.
2. Off-the-shelf separation (bird MixIT), even with the paper's noise filter, does not help on our data.
3. Every attempt so far to raise co-occurring-species recall has failed:
   - splitting the input (doc 27);
   - species-specific views (doc 28);
   - human boxes (doc 32);
   - detectors (docs 38, 45);
   - grid (doc 41);
   - MixIT + filter (this doc).

   The only component with a clear ranking gain is the per-call branch **when the calls are found by people**.

## Files

- `results/overlap_penalty/hpc/metrics.json`
- `results/mixit_branch/hpc/eval_{MXF,MX}/`
- Code: `src/b62_overlap_penalty.py`, `src/b63_mixit_branch.py`, `src/hpc_penalty.sh`, `src/hpc_mixit.sh`.
