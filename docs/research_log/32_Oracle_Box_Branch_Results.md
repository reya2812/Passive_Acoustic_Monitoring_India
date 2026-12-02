# 32 — Step 1 results: the two-branch system with perfect (human) boxes

> **Correction (2026-11-27, 11:20):** some GPU scoring processes ran out of memory and crashed without stopping the run. Doc 32's V5 human-box scores were missing for 5,935 of 21,635 windows (27%; 397 on test), and the doc 41 grid for 2,024 windows (7%). Those windows fell back to whole-clip Perch. Doc 41 check A (timing only) and doc 38 were complete. The numbers marked here are being re-run with full coverage (job 17773); do not quote them until the re-run is in. In particular, doc 41's "removing the pitch limits raised the gain" compares a complete run with an incomplete one.

> **Re-run done (job 17773, full coverage):** V5 test cmAP 0.645, vs NONE **+0.057 [+0.035, +0.082]**, Jharkhand +0.003, CSR −0.006 → still **GO**. SIL vs NONE: test −0.014, Jharkhand −0.029 [−0.051, −0.015], CSR −0.054, so it still hurts. Corrected outputs: `results/oracle_boxes/hpc/eval_fixed/`.


Plan and decision rule: doc 31, written before any result.

Runs:
- Plaksha HPC, Slurm job 17621 (RTX PRO 6000 MIG slice, 16 workers), 13 min, 2026-11-27.
- About 80% of the SIL scores came from the earlier run on the Mac, resumed on the HPC.
- Code: `src/b46_box_scores.py`, `src/b47_oracle_eval.py`, `src/b48_oracle_diagnostics.py`, `src/hpc_oracle_job.sh`.
- Outputs: `results/oracle_boxes/hpc/`.

## Decision: **GO** (by the pre-registered rule)

Val picked **V5** (cut-out style: 5 s centred on the box, rest turned down 20 dB, band-limited), λ = 1.

Pick minus the NONE control (same refit, no box features):

| Measure | Diff | 95% CI | Rule | Met? |
|---|---|---|---|---|
| test cmAP | **+0.047** | [+0.028, +0.069] | ≥ +0.02, lower bound > 0 | yes |
| test_region (Jharkhand) cmAP | +0.001 | [−0.019, +0.017] | ≥ −0.01 | yes |
| CSR (co-occurring species recall) | +0.005 | [−0.013, +0.030] | ≥ +0.05, lower bound > 0 | no |

GO needs either the cmAP leg or the CSR leg. The cmAP leg passed, so the result is GO.

## All candidates (test cmAP; LF-1 = 0.583)

| System | test cmAP | Birds | Frogs | Mammals | Jharkhand | CSR vs NONE |
|---|---|---|---|---|---|---|
| LF-1 (current) | 0.583 | — | — | — | 0.422 | — |
| NONE (refit, no boxes) | 0.588 | 0.632 | 0.495 | 0.317 | 0.426 | — |
| **V5 (cut-out)** | **0.635** | **0.678** | 0.490 | **0.439** | 0.427 | +0.005 |
| SIL (silence, same timeline) | 0.574 | 0.617 | 0.485 | 0.306 | 0.385 | **−0.054** [−0.083, −0.030] |
| BOTH | 0.635 | 0.680 | 0.490 | 0.414 | 0.430 | +0.007 |

- The **professor's silence version (SIL) made things worse**, especially on Jharkhand (−0.041 vs NONE, CI [−0.064, −0.018]) and on co-occurring species.
- V5 differs from SIL in two ways at once: the 5 s input is re-centred on the call, and the rest is turned down 20 dB instead of set to zero. This test cannot tell which of the two matters.
- Learned weights (median): for birds, the per-call score gets **more** weight than the whole clip (0.53 vs 0.28). For mammals it takes over completely (1.09 vs 0.01). For frogs, Head A dominates and the per-call weight is 0.37.

## Is the gain just "the box gives away where the calls are"? (diagnostics, b48)

| Test windows | LF-1 | V5 | Diff [95% CI] |
|---|---|---|---|
| All (2,756) | 0.583 | 0.635 | +0.052 [+0.031, +0.072] |
| **Only windows with boxes** (1,298) | 0.656 | 0.725 | **+0.069** [+0.037, +0.096] |
| Only windows without boxes (1,458) | 0.733 | 0.747 | +0.014 [−0.004, +0.025] |

The gain is largest **among windows that all have boxes**. There, having a box cannot help ranking, so the gain comes from better naming of the boxed calls, not from box presence.

By group (all test windows):
- birds **+0.05**;
- mammals **+0.12** (7 species, small);
- frogs **−0.01** (no gain).

Jharkhand: +0.005 overall; +0.033 [−0.017, +0.063] within windows that have boxes.

## What this means

1. **A perfect detector plus Perch on each call clearly ranks species better on birds and mammals** (+0.05 macro AP on test). That is worth building, because the detector has room to lose some of the gain.
2. **It does not fix co-occurring species (CSR +0.005).** Naming each call better did not raise recall for windows with 2+ labelled species. So the overlap problem is not solved by this alone.
3. **Frogs gain nothing.** 63% of frog boxes have no pitch limits, and frog calls are short pulses, so a frog detector is lower priority.
4. **Jharkhand barely moves**, so generalisation to a new region is unproven.
5. **The masking choice matters.** Silence on the same timeline hurt, while the re-centred, attenuated cut-out helped. Build the detector branch with V5-style inputs. If the professor wants the same timeline, test it separately (silence vs −20 dB, re-centred vs not).

## Known optimism (from doc 31)

Human boxes have no missed calls, no fake boxes and tight edges. A real detector will lose part of the +0.047. Step 2 is to train the detector on birds and measure box recall. Step 3 swaps in the detector's boxes and re-runs exactly this evaluation.
